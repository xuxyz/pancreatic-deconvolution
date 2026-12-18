"""Evaluate the moment-matched logistic-normal extension on all 384 atlas cases."""
from full_suite import ROOT,TYPES,dataset,seed_for,laplace
from run_followup import metrics
from lognormal_deconvolution import prior_parameters,moment_model,fit_moments,sample_profiles
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

BASE=ROOT/'results/full/islet48_main'
OUT=ROOT/'results/full/followup/lognormal'

def prepare(homoskedastic=False):
    OUT.mkdir(parents=True,exist_ok=True)
    counts,meta,genes=dataset('islet48')
    config=json.loads((BASE/'config.json').read_text())
    donors=config['eligible_donors']
    cases=pd.read_csv(BASE/'cases.csv').query("scenario=='held_out_donor'")
    bygene={g:i for i,g in enumerate(genes)}
    for donor,sub in cases.groupby('donor'):
        first=np.load(BASE/'cases'/f'{sub.case_id.iloc[0]}.npz')
        panel=np.array([bygene[g] for g in first['gene_names']])
        profiles=[]
        for train in donors:
            if train==donor:continue
            cols=[]
            for t in TYPES:
                ids=np.flatnonzero(meta.donor.eq(train)&meta.cell_type.eq(t))
                s=np.asarray(counts[ids][:,panel].sum(0)).ravel()+.5
                cols.append(s/s.sum())
            profiles.append(np.array(cols).T)
        center,var=prior_parameters(np.array(profiles))
        if homoskedastic:
            var=np.broadcast_to(np.median(var,axis=0),var.shape).copy()
        np.testing.assert_allclose(center,first['phi'],atol=1e-10)
        mean,cov=moment_model(center,var,np.random.default_rng(seed_for(('moments',donor))))
        np.savez_compressed(OUT/f'prior_{seed_for(donor)}.npz',center=center,variance=var,mean=mean,cov=cov)
    print('Prepared 24 training-only priors',flush=True)

def one(task):
    row,out=task
    path=out/f"{row['case_id']}.json"
    if path.exists():return
    with threadpool_limits(1):
        d=np.load(BASE/'cases'/f"{row['case_id']}.npz")
        prior=np.load(out/f"prior_{seed_for(row['donor'])}.npz")
        rng=np.random.default_rng(seed_for(('lognormal',row['case_id'])))
        fixed,*_=laplace(d['y'],d['phi'],rng)
        draws,diag=fit_moments(d['y'],prior['mean'],prior['cov'],fixed.mean(0),rng)
        rec=dict(row,**diag,predictions=metrics(draws,d['truth']))
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rec));tmp.replace(path)

def summarize():
    pred=[];diags=[]
    for p in OUT.glob('*.json'):
        rec=json.loads(p.read_text());vals=rec.pop('predictions')
        diags.append(rec);pred.extend(dict(rec,**r) for r in vals)
    d=pd.DataFrame(diags);p=pd.DataFrame(pred)
    assert len(d)==384
    p.to_csv(OUT/'predictions.csv',index=False);d.to_csv(OUT/'diagnostics.csv',index=False)
    print(p.groupby('depth')[['mae','coverage','width','interval_score']].mean())
    print(d.groupby('depth').passed.agg(['sum','size']))

def simulation():
    # Check calibration under actual lognormal prior and multinomial counts.
    cases=pd.read_csv(BASE/'cases.csv').query("scenario=='held_out_donor'")
    donors=sorted(cases.donor.unique())
    out=[]
    for depth in [2000,20000]:
        for i in range(100):
            rng=np.random.default_rng(seed_for(('lognormal_sim',depth,i)))
            donor=donors[i%len(donors)]
            prior=np.load(OUT/f'prior_{seed_for(donor)}.npz')
            phi=sample_profiles(prior['center'],prior['variance'],rng,1)[0]
            theta=rng.dirichlet(np.ones(5))
            y=rng.multinomial(depth,phi@theta)
            fixed,*_=laplace(y,prior['center'],rng)
            draws,diag=fit_moments(y,prior['mean'],prior['cov'],fixed.mean(0),rng)
            out.extend(dict(depth=depth,rep=i,**diag,**r) for r in metrics(draws,theta))
    f=pd.DataFrame(out)
    f.to_csv(OUT/'model_matched.csv',index=False)
    print('Model-matched simulation:');print(f.groupby('depth')[['mae','coverage','width','interval_score']].mean())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['prepare','evaluate','simulate']);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--homoskedastic',action='store_true')
    args=p.parse_args()
    if args.homoskedastic:
        OUT=OUT.parent/'lognormal_homoskedastic'
    if args.step=='prepare':
        with threadpool_limits(1):prepare(args.homoskedastic)
    elif args.step=='evaluate':
        cases=pd.read_csv(BASE/'cases.csv').query("scenario=='held_out_donor'").to_dict('records')
        with ProcessPoolExecutor(args.workers) as pool:
            for i,_ in enumerate(pool.map(one,[(r,OUT) for r in cases]),1):
                if i%40==0:print('Lognormal',i,'/',len(cases),flush=True)
        summarize()
    else:
        with threadpool_limits(1):simulation()
