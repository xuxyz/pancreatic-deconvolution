"""Explore smaller Dirichlet concentrations with matched moment inference.

Select using existing nested validation mixtures only, and evaluate on the
original outer cases. Separate from the original Gibbs-based tuning experiment.
"""
from full_suite import ROOT, seed_for, laplace
from run_followup import metrics
from final_sensitivity import moments
from lognormal_deconvolution import fit_moments
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import json
import numpy as np
import pandas as pd

BASE = ROOT/'results/full/islet48_main'
FOL = ROOT/'results/full/followup'
OUT = FOL/'weak_prior_sensitivity'
GRID = [10,30,100,300,1000,3000,10000]


def fit(task):
    row,kappa,stage=task
    path=OUT/stage/f"{row['case_id']}_{kappa}.json"
    if path.exists():
        return
    folder=FOL/'inner_cases' if stage=='inner' else BASE/'cases'
    with threadpool_limits(1),np.load(folder/f"{row['case_id']}.npz") as d:
        rng=np.random.default_rng(seed_for(('weak_moment',stage,row['case_id'])))
        pilot,*_=laplace(d['y'],d['phi'],rng)
        mean,cov=moments(d['phi'],kappa)
        samples,diag=fit_moments(d['y'],mean,cov,pilot.mean(0),rng)
        rec=dict(row,fitted_kappa=kappa,**diag,predictions=metrics(samples,d['truth']))
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec));tmp.replace(path)


def run(tasks,stage):
    (OUT/stage).mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(fit,tasks),1):
            if i%192==0 or i==len(tasks):
                print(stage,i,'/',len(tasks),flush=True)


def collect(stage):
    pred=[];diag=[]
    for path in sorted((OUT/stage).glob('*.json')):
        rec=json.loads(path.read_text());vals=rec.pop('predictions')
        diag.append(rec);pred.extend(dict(rec,**v) for v in vals)
    return pd.DataFrame(pred),pd.DataFrame(diag)


def main():
    inner=pd.read_csv(FOL/'inner_manifest.csv')
    run([(r,k,'inner') for r in inner.to_dict('records') for k in GRID],'inner')
    pred,diag=collect('inner')
    assert len(diag)==len(inner)*len(GRID)
    cols=['coverage','mae','width','interval_score']
    keys=['outer','depth','fitted_kappa']
    score=pred.groupby(keys)[cols].mean().join(diag.groupby(keys).passed.agg(['sum','size'])).reset_index()
    score.to_csv(OUT/'inner_scores.csv',index=False)
    rows=[]
    for (outer,depth),g in score.groupby(['outer','depth']):
        good=g[g['sum']==g['size']].copy()
        fallback=good.empty
        if fallback:good=g[g.fitted_kappa.eq(10000)].copy()
        chosen=good.assign(distance=(good.coverage-.9).abs()).sort_values(
            ['distance','mae','fitted_kappa']).iloc[0]
        rows.append(dict(donor=outer,depth=depth,fitted_kappa=int(chosen.fitted_kappa),
                         validation_coverage=chosen.coverage,fallback=fallback))
    selected=pd.DataFrame(rows)
    selected.to_csv(OUT/'selected_kappa.csv',index=False)
    print(selected.groupby(['depth','fitted_kappa']).size().to_string(),flush=True)
    outer=pd.read_csv(BASE/'cases.csv').query("scenario=='held_out_donor'").merge(
        selected,on=['donor','depth'],validate='many_to_one')
    run([(r,int(r.pop('fitted_kappa')),'outer') for r in outer.to_dict('records')],'outer')
    pred,diag=collect('outer')
    assert len(diag)==384 and diag.case_id.is_unique
    pred.to_csv(OUT/'predictions.csv',index=False)
    diag.to_csv(OUT/'diagnostics.csv',index=False)
    macro=pred.groupby(['depth','donor'])[cols].mean().groupby('depth').mean()
    macro.to_csv(OUT/'metrics.csv')
    print(macro.to_string())
    print(diag.groupby('depth').passed.agg(['sum','size']))
    print('Inner diagnostic pass by concentration')
    print(score.groupby(['depth','fitted_kappa'])[['sum','size']].sum())
    print('Inner mean coverage')
    print(score.groupby(['depth','fitted_kappa'])[cols].mean())

if __name__=='__main__':
    main()
