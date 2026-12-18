from full_suite import ROOT, TYPES, dataset, reference, aggregate_by_donor, seed_for
from followup_models import fast_gibbs, build
from run_interim import mixture
import argparse
import concurrent.futures as cf
import json
import time
import numpy as np
import pandas as pd

BASE = ROOT/'results/full/islet48_main'
OUT = ROOT/'results/full/followup'
GRID = [300, 1000, 3000, 10000]
DEPTHS = [2000, 20000]
N_INNER = 4
N_MIX = 2

def prepare():
    counts, meta, genes = dataset('islet48')
    donors = json.loads((BASE/'config.json').read_text())['eligible_donors']
    ids = np.flatnonzero(meta.donor.isin(donors) & meta.cell_type.isin(TYPES))
    selected_meta = meta.iloc[ids].reset_index(drop=True)
    agg, am = aggregate_by_donor(counts[ids], selected_meta)
    out = OUT/'inner_cases'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for outer in donors:
        candidates=[d for d in donors if d!=outer]
        validation=sorted(candidates,key=lambda d:seed_for(('inner',outer,d)))[:N_INNER]
        for val in validation:
            train=np.flatnonzero(~am.donor.isin([outer,val]))
            assert set(am.iloc[train].donor)==set(donors)-{outer,val}
            phi,features=reference(agg,am,train,500)
            pool=np.flatnonzero(meta.donor.eq(val)&meta.cell_type.isin(TYPES))
            rng=np.random.default_rng(seed_for(('inner_mixture',outer,val)))
            for m in range(N_MIX):
                parts=[]
                comp=rng.multinomial(100,rng.dirichlet(np.ones(5)))
                for t,n in zip(TYPES,comp):
                    cells=pool[meta.iloc[pool].cell_type.to_numpy()==t]
                    chosen=rng.choice(cells,n,replace=True)
                    parts.append(np.asarray(counts[chosen][:,features].sum(0)).ravel())
                parts=np.array(parts)
                mass=parts.sum(axis=0)
                truth=parts.sum(axis=1)/parts.sum()
                for depth in DEPTHS:
                    cid=str(seed_for((outer,val,m,depth)))+'_'+str(m)+'_'+str(depth)
                    y=rng.multinomial(depth,mass/mass.sum())
                    np.savez_compressed(out/f'{cid}.npz', y=y,phi=phi,truth=truth)
                    rows.append(dict(outer=outer,donor=val,mixture=m,depth=depth,case_id=cid))
    frame=pd.DataFrame(rows)
    assert frame.case_id.is_unique
    frame.to_csv(OUT/'inner_manifest.csv',index=False)
    (OUT/'design.json').write_text(json.dumps(dict(grid=GRID,inner_donors=N_INNER,mixtures=N_MIX,depths=DEPTHS,
        selection='closest to 0.9 coverage by depth, among candidates with every validation fit passing; MAE tie break; fallback 10000 if none',
        steps=[[1500,4000],[4000,12000],[8000,32000]],exploratory=True),indent=2))
    print('Prepared',len(frame),'inner cases',flush=True)

def metrics(draws,truth):
    lo,hi=np.quantile(draws,[.05,.95],axis=0)
    upper=np.quantile(draws,.9,axis=0)
    mean=draws.mean(0)
    return [dict(cell_type=t,truth=float(truth[i]),estimate=float(mean[i]),
                 mae=float(abs(mean[i]-truth[i])),lower=float(lo[i]),upper=float(hi[i]),
                 coverage=float(lo[i]<=truth[i]<=hi[i]),width=float(hi[i]-lo[i]),
                 upper90=float(upper[i]),upper_cover=float(truth[i]<=upper[i]),
                 interval_score=float(hi[i]-lo[i]+20*max(lo[i]-truth[i],truth[i]-hi[i],0)))
            for i,t in enumerate(TYPES)]

def fit(task):
    row,kappa,stage=task
    path=OUT/stage/f"{row['case_id']}_{kappa}.json"
    if path.exists():return
    cases=OUT/'inner_cases' if stage=='inner_fits' else BASE/'cases'
    with np.load(cases/f"{row['case_id']}.npz") as data:
        y,phi,truth=data['y'],data['phi'],data['truth']
    start=time.time()
    for burn,n in [(1500,4000),(4000,12000),(8000,32000)]:
        draws,diag=fast_gibbs(y,phi,kappa,seed_for((stage,row['case_id'],kappa,n)),burn,n)
        if diag['passed']:break
    record=dict(row,kappa=kappa,**diag,seconds=time.time()-start,
                predictions=metrics(draws,truth))
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(record))
    temp.replace(path)

def run(tasks,stage,workers):
    (OUT/stage).mkdir(exist_ok=True)
    todo=[t for t in tasks if not (OUT/stage/f"{t[0]['case_id']}_{t[1]}.json").exists()]
    print(stage,len(todo),'remaining of',len(tasks),flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(fit,todo),1):
            if i%20==0 or i==len(todo):print(stage,i,'/',len(todo),flush=True)

def read(stage):
    pred=[];diags=[]
    for path in sorted((OUT/stage).glob('*.json')):
        rec=json.loads(path.read_text()); vals=rec.pop('predictions')
        diags.append(rec)
        pred.extend([dict(rec,**v) for v in vals])
    return pd.DataFrame(pred),pd.DataFrame(diags)

def select():
    p,d=read('inner_fits')
    assert len(d)==len(pd.read_csv(OUT/'inner_manifest.csv'))*len(GRID)
    cols=['outer','depth','kappa']
    diag=d.groupby(cols).passed.agg(['sum','size']).reset_index()
    stats=p.groupby(cols)[['coverage','mae','width','interval_score']].mean().reset_index().merge(diag,on=cols)
    stats.to_csv(OUT/'inner_scores.csv',index=False)
    rows=[]
    for (outer,depth),group in stats.groupby(['outer','depth']):
        good=group[group['sum']==group['size']].copy()
        fallback=good.empty
        if fallback:good=group[group.kappa.eq(10000)].copy()
        chosen=good.assign(distance=(good.coverage-.9).abs()).sort_values(['distance','mae','kappa']).iloc[0]
        rows.append(dict(outer=outer,depth=depth,kappa=int(chosen.kappa),fallback=fallback,
                         validation_coverage=chosen.coverage,validated=not fallback))
    pd.DataFrame(rows).to_csv(OUT/'selected_kappa.csv',index=False)
    print(pd.DataFrame(rows).groupby(['depth','kappa']).size(),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['prepare','tune','evaluate','summarize'])
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.step=='prepare':prepare()
    elif args.step=='tune':
        build()
        tasks=[(r,k,'inner_fits') for r in pd.read_csv(OUT/'inner_manifest.csv').to_dict('records') for k in GRID]
        run(tasks,'inner_fits',args.workers)
        select()
    elif args.step=='evaluate':
        build()
        chosen=pd.read_csv(OUT/'selected_kappa.csv')
        cases=pd.read_csv(BASE/'cases.csv').query("scenario=='held_out_donor'").merge(chosen,left_on=['donor','depth'],right_on=['outer','depth'],suffixes=('_profile',''))
        tasks=[(r,int(r.pop('kappa')),'outer_fits') for r in cases.to_dict('records')]
        run(tasks,'outer_fits',args.workers)
    else:
        p,d=read('outer_fits')
        assert len(d)==384
        p.to_csv(OUT/'coverage_tuned_predictions.csv',index=False)
        d.to_csv(OUT/'coverage_tuned_diagnostics.csv',index=False)
        print(p.groupby('depth')[['coverage','mae','width','interval_score']].mean())
        print(d.groupby('depth').passed.agg(['sum','size']))

if __name__=='__main__':main()
