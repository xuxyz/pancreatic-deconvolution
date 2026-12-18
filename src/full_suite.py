"""Donor-held-out experiments.

Prepare observations first, then fit each case independently with deterministic
seeds. Worker processes never download data or write to the same checkpoint.
"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import argparse
import concurrent.futures
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln
from run_interim import load_counts, reference, TYPES
from models import constrained_ls, laplace
from reference_uncertainty import gibbs
from uncertain_vi import cavi


def seed_for(text):
    return int.from_bytes(hashlib.sha256(str(text).encode()).digest()[:4], 'little')


def dataset(name):
    if name == 'baron':
        return load_counts()
    folder = ROOT / 'data/external/islet48_processed'
    return sparse.load_npz(folder/'counts.npz'), pd.read_csv(folder/'cells.csv', keep_default_na=False), np.load(folder/'genes.npy')


def tune(counts, meta, reference_ids, ngenes):
    """Nested donor prediction; cache aggregate counts to avoid repeated sparse reads."""
    candidates = np.array([100., 1000., 10000., 100000., 1000000.])
    donors = sorted(meta.iloc[reference_ids].donor.unique())
    rows = []
    # All inner validation donors; no random outcome-based subset selection.
    for val in donors:
        train = reference_ids[meta.iloc[reference_ids].donor.to_numpy() != val]
        phi, features = reference(counts, meta, train, ngenes)
        for j,t in enumerate(TYPES):
            ids = reference_ids[(meta.iloc[reference_ids].donor.to_numpy()==val) & (meta.iloc[reference_ids].cell_type.to_numpy()==t)]
            y = np.asarray(counts[ids][:, features].sum(axis=0)).ravel()
            for kap in candidates:
                a = kap * phi[:, j]
                score = (gammaln(kap)-gammaln(kap+y.sum()) + (gammaln(a+y)-gammaln(a)).sum())/y.sum()
                rows.append({'validation_donor':val, 'cell_type':t, 'kappa':kap,'score':score})
    frame = pd.DataFrame(rows)
    selected = float(frame.groupby('kappa').score.mean().idxmax())
    return selected, frame


def aggregate_by_donor(counts, meta):
    """One labelled donor-type pseudobulk row, for fast nested feature/prior fitting."""
    values, rows = [], []
    for (donor,t), ids in meta.groupby(['donor','cell_type']).groups.items():
        values.append(sparse.csr_matrix(counts[np.asarray(list(ids))].sum(axis=0)))
        rows.append({'cell_id':donor+'_'+t, 'donor':donor,'cell_type':t})
    return sparse.vstack(values).tocsr(), pd.DataFrame(rows)


def prepare(args):
    counts, meta, genes = dataset(args.dataset)
    directory = ROOT/'results/full'/args.name
    (directory/'cases').mkdir(parents=True, exist_ok=True)
    ids = np.flatnonzero(meta.cell_type.isin(TYPES))
    eligibility = pd.crosstab(meta.iloc[ids].donor,meta.iloc[ids].cell_type).reindex(columns=TYPES,fill_value=0)
    eligible = sorted(eligibility.index[(eligibility>=20).all(axis=1)])
    eligibility.to_csv(directory/'donor_type_counts.csv')
    if args.max_donors and len(eligible)>args.max_donors:
        # Fixed hash-based selection within disease strata, without model outcomes.
        donor_disease=meta.groupby('donor').disease.first() if 'disease' in meta else pd.Series('unknown',index=eligible)
        chosen=[]
        groups=sorted(donor_disease.loc[eligible].unique())
        for disease in groups:
            pool=[d for d in eligible if donor_disease[d]==disease]
            chosen.extend(sorted(pool,key=lambda d:seed_for(d))[:args.max_donors//len(groups)])
        for donor in sorted(eligible,key=lambda d:seed_for(d)):
            if len(chosen)>=args.max_donors:break
            if donor not in chosen:chosen.append(donor)
        eligible=sorted(chosen)
    meta_sel = meta.iloc[ids].reset_index(drop=True)
    aggregated, aggregate_meta = aggregate_by_donor(counts[ids],meta_sel)
    manifest=[]; tuning=[]
    for donor in eligible:
        refids=ids[meta.iloc[ids].donor.to_numpy()!=donor]
        refids=refids[np.isin(meta.iloc[refids].donor,eligible)]
        agg_ids=np.flatnonzero(aggregate_meta.donor.isin(eligible)&aggregate_meta.donor.ne(donor))
        phi,features=reference(aggregated,aggregate_meta,agg_ids,args.genes)
        kap,scores=tune(aggregated,aggregate_meta,agg_ids,args.genes)
        scores['outer_donor']=donor;tuning.append(scores)
        print('Prepare',args.dataset,donor,'kappa',kap,flush=True)
        for seed in args.seeds:
            rng=np.random.default_rng(seed_for((args.dataset,donor,seed,args.genes)))
            same_ref=[];pool=[]
            for t in TYPES:
                avail=ids[(meta.iloc[ids].donor.to_numpy()==donor)&(meta.iloc[ids].cell_type.to_numpy()==t)]
                avail=rng.permutation(avail);half=len(avail)//2
                same_ref.extend(avail[:half]);pool.extend(avail[half:])
            same_ref=np.array(same_ref);pool=np.array(pool)
            samephi,_=reference(counts,meta,same_ref,args.genes,fixed_features=features)
            assert not set(refids)&set(pool) and not set(same_ref)&set(pool)
            bias=np.exp(np.random.default_rng(seed_for((donor,seed,'bias'))).normal(0,.5,len(features)))
            for mix in range(args.mixtures):
                cell_n=rng.multinomial(100,rng.dirichlet(np.ones(5)))
                parts=[];cell_ids=[]
                for t,n in zip(TYPES,cell_n):
                    avail=pool[meta.iloc[pool].cell_type.to_numpy()==t]
                    sampled=rng.choice(avail,size=n,replace=True)
                    parts.append(np.asarray(counts[sampled][:,features].sum(axis=0)).ravel())
                    cell_ids.extend(meta.iloc[sampled].cell_id.tolist())
                parts=np.asarray(parts,dtype=float)
                prob=parts.sum(axis=0)/parts.sum()
                truth=parts.sum(axis=1)/parts.sum()
                matched_truth=rng.dirichlet(np.ones(5))
                shifted=parts*bias
                for depth in args.depths:
                    y=rng.multinomial(depth,prob)
                    for scenario in args.scenarios:
                        target=truth; observation=y;component=parts
                        if scenario=='model_matched':
                            target=matched_truth;observation=rng.multinomial(depth,phi@target)
                        elif scenario=='gene_bias':
                            component=shifted;target=component.sum(axis=1)/component.sum()
                            observation=rng.multinomial(depth,component.sum(axis=0)/component.sum())
                        case=dict(dataset=args.dataset,donor=donor,seed=seed,mixture=mix,depth=depth,scenario=scenario,genes=args.genes,kappa=kap)
                        key=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()[:18]
                        case['case_id']=key
                        path=directory/'cases'/f'{key}.npz'
                        np.savez_compressed(path,y=observation,phi=samephi if scenario=='same_donor' else phi,
                                            truth=target,parts=component,cell_fraction=cell_n/100,
                                            gene_names=genes[features],source_cells=np.array(cell_ids),metadata=json.dumps(case))
                        manifest.append(case)
    pd.DataFrame(manifest).to_csv(directory/'cases.csv',index=False)
    pd.concat(tuning).to_csv(directory/'kappa_tuning.csv',index=False)
    config=vars(args).copy();config['eligible_donors']=eligible
    config['reference_policy']='Selected eligible donors only; held-out donor excluded. Nested prior tuning uses labelled donor pseudobulks.'
    (directory/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('Saved',len(manifest),'cases',flush=True)


def posterior_rows(draws,truth,metadata,method,info):
    lo,hi=np.quantile(draws,[.05,.95],axis=0)
    result=[]
    for j,t in enumerate(TYPES):
        tr=float(truth[j]); estimate=float(draws[:,j].mean())
        width=float(hi[j]-lo[j])
        # Proper interval score at alpha=.1, useful alongside coverage and width.
        interval_score=width+20*max(0.,lo[j]-tr)+20*max(0.,tr-hi[j])
        result.append(dict(metadata,method=method,cell_type=t,truth=tr,estimate=estimate,
                           absolute_error=abs(estimate-tr),lower=float(lo[j]),upper=float(hi[j]),
                           covered=bool(lo[j]<=tr<=hi[j]),width=width,interval_score=interval_score,
                           **info))
    return result


def fit_one(task):
    path,outdir,kappa_override,short=task
    d=np.load(path);meta=json.loads(str(d['metadata']));rng=np.random.default_rng(seed_for((meta['case_id'],kappa_override)))
    suffix='main' if kappa_override is None else 'kappa'+str(int(kappa_override))
    checkpoint=outdir/f"{meta['case_id']}_{suffix}.json"
    if checkpoint.exists():return {'cached':True}
    y,phi,truth=d['y'],d['phi'],d['truth'];output=[]; diagnostics=[]
    t0=time.time()
    try:
        if kappa_override is None:
            ls=constrained_ls(y,phi)
            output.extend([dict(meta,method='simplex_LS',cell_type=t,truth=float(truth[j]),estimate=float(ls[j]),absolute_error=float(abs(ls[j]-truth[j]))) for j,t in enumerate(TYPES)])
            draws,_,_,grad=laplace(y,phi,rng)
            output.extend(posterior_rows(draws,truth,meta,'fixed_Laplace',{}))
        if meta['scenario'] in ['held_out_donor','gene_bias','cross_study'] or meta['dataset']=='baron_SimBu' or kappa_override is not None:
            kappa=meta['kappa'] if kappa_override is None else kappa_override
            method='uncertain_Gibbs' if kappa_override is None else f'uncertain_Gibbs_kappa{int(kappa)}'
            chains,info=gibbs(y,phi,kappa,rng,warmup=1500,draws=3000)
            # Extend only fits with an identified sampling concern.
            if info['max_rhat']>1.02 or info['min_chain_ess']<100:
                chains,info=gibbs(y,phi,kappa,rng,warmup=4000,draws=10000)
                info['extended']=True
            info['diagnostic_pass']=bool(info['max_rhat']<=1.02 and info['min_chain_ess']>=100)
            diagnostics.append(dict(meta,method=method,**info))
            output.extend(posterior_rows(chains.reshape(-1,5),truth,meta,method,{'diagnostic_pass':info['diagnostic_pass']}))
            if meta['mixture']==0:
                np.savez_compressed(outdir/f"{meta['case_id']}_{suffix}_chains.npz",chains=chains)
            if kappa_override is None:
                samples,vi=cavi(y,phi,kappa,rng)
                vi.pop('alpha');vi.pop('profile_alpha')
                output.extend(posterior_rows(samples,truth,meta,'uncertain_CAVI',{'diagnostic_pass':bool(vi['converged'])}))
                diagnostics.append(dict(meta,method='uncertain_CAVI',**vi))
        record={'predictions':output,'diagnostics':diagnostics,'elapsed_seconds':time.time()-t0,'error':None}
    except Exception as e:
        record={'predictions':output,'diagnostics':diagnostics,'elapsed_seconds':time.time()-t0,'error':repr(e),'case':meta}
    temp=checkpoint.with_suffix('.tmp');temp.write_text(json.dumps(record));temp.replace(checkpoint)
    return {'case':meta['case_id'],'seconds':round(time.time()-t0,1),'error':record['error']}


def fit(args):
    folder=ROOT/'results/full'/args.name
    checkpoints=folder/'checkpoints';checkpoints.mkdir(exist_ok=True)
    cases=pd.read_csv(folder/'cases.csv')
    if args.scenario:cases=cases[cases.scenario.isin(args.scenario)]
    if args.limit_mixtures:cases=cases[cases.mixture<args.limit_mixtures]
    tasks=[(folder/'cases'/f'{row.case_id}.npz',checkpoints,args.kappa,False) for row in cases.itertuples()]
    started=time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,res in enumerate(pool.map(fit_one,tasks,chunksize=1)):
            if i%10==0 or res.get('error'):print(i+1,'/',len(tasks),res,'elapsed',round(time.time()-started),flush=True)
    summarize(folder)


def summarize(folder):
    records=[json.loads(p.read_text()) for p in sorted((folder/'checkpoints').glob('*.json'))]
    preds=pd.DataFrame([x for r in records for x in r['predictions']]);diags=pd.DataFrame([x for r in records for x in r['diagnostics']])
    errors=[r for r in records if r.get('error')]
    preds.to_csv(folder/'predictions.csv',index=False);diags.to_csv(folder/'diagnostics.csv',index=False)
    (folder/'errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    if not len(preds):return
    group=['dataset','scenario','method','donor','depth','genes']
    per_donor=preds.groupby(group).agg(mae=('absolute_error','mean'),coverage=('covered','mean'),width=('width','mean'),interval_score=('interval_score','mean'),n=('truth','size')).reset_index()
    per_donor.to_csv(folder/'metrics_by_donor.csv',index=False)
    macro=per_donor.groupby(['dataset','scenario','method','depth','genes']).agg(mae=('mae','mean'),coverage=('coverage','mean'),width=('width','mean'),interval_score=('interval_score','mean'),n_donors=('donor','nunique')).reset_index()
    macro.to_csv(folder/'metrics_macro.csv',index=False)
    preds['bin']=pd.cut(preds.truth,[-1e-12,0,.05,.2,1],labels=['zero','(0,.05]','(.05,.2]','(.2,1]'])
    preds.groupby(group+['bin'],observed=True).agg(mae=('absolute_error','mean'),coverage=('covered','mean'),width=('width','mean'),n=('truth','size')).to_csv(folder/'metrics_by_contribution.csv')
    preds.groupby(group+['cell_type']).agg(mae=('absolute_error','mean'),coverage=('covered','mean'),width=('width','mean'),n=('truth','size')).to_csv(folder/'metrics_by_type.csv')
    print('Summarized',len(records),'fits;',len(errors),'errors',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--dataset',choices=['baron','islet48'],default='baron');p.add_argument('--name',required=True)
    p.add_argument('--genes',type=int,default=500);p.add_argument('--seeds',nargs='+',type=int,default=[4762,4763])
    p.add_argument('--mixtures',type=int,default=20);p.add_argument('--depths',nargs='+',type=int,default=[2000,20000]);p.add_argument('--max-donors',type=int,default=0)
    p.add_argument('--scenarios',nargs='+',default=['held_out_donor','same_donor','model_matched','gene_bias'])
    p=sub.add_parser('fit');p.add_argument('--name',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--kappa',type=float)
    p.add_argument('--scenario',nargs='+');p.add_argument('--limit-mixtures',type=int,default=0)
    p=sub.add_parser('summarize');p.add_argument('--name',required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args)
    elif args.action=='fit':fit(args)
    else:summarize(ROOT/'results/full'/args.name)
