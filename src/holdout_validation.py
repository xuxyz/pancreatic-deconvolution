"""Confirm follow-up comparisons on the eight unused eligible atlas donors.

Use the original 24 donors for all reference and hyperparameter estimation.
The new donor counts are used only to generate observations and ground truth.
"""
from full_suite import ROOT, TYPES, dataset, reference, aggregate_by_donor, seed_for, laplace
from run_followup import metrics
from final_sensitivity import moments
from lognormal_deconvolution import prior_parameters, moment_model, fit_moments
from threadpoolctl import threadpool_limits
import json
import numpy as np
import pandas as pd

BASE=ROOT/'results/full/islet48_main'
FOL=ROOT/'results/full/followup'
OUT=FOL/'unused_donors'


def main():
    OUT.mkdir(exist_ok=True)
    counts,meta,genes=dataset('islet48')
    training=json.loads((BASE/'config.json').read_text())['eligible_donors']
    census=pd.crosstab(meta.donor,meta.cell_type).reindex(columns=TYPES,fill_value=0)
    test=sorted(set(census[census.ge(20).all(1)].index)-set(training))
    assert len(test)==8 and not set(test)&set(training)
    tr=np.flatnonzero(meta.donor.isin(training)&meta.cell_type.isin(TYPES))
    agg,am=aggregate_by_donor(counts[tr],meta.iloc[tr].reset_index(drop=True))
    phi,features=reference(agg,am,np.arange(len(am)),500)

    # New test donors do not enter selection. Freeze a global concentration
    # per depth using the previous inner grid (all its donors are now training).
    score=pd.read_csv(FOL/'weak_prior_sensitivity/inner_scores.csv')
    grid=score.groupby(['depth','fitted_kappa'])[['coverage','mae']].mean().reset_index()
    grid['distance']=abs(grid.coverage-.9)
    chosen=grid.sort_values(['depth','distance','mae','fitted_kappa']).groupby('depth').first()
    # Calibrate one global radius per depth using training donors' earlier
    # held-out predictions. This uses only the original 24 training donors.
    fixed=pd.read_csv(BASE/'predictions.csv').query("scenario=='held_out_donor' and method=='fixed_Laplace'")
    assert set(fixed.donor)==set(training)
    radius=fixed.groupby('depth').absolute_error.quantile(.9,interpolation='higher')
    config=dict(training=training,test=test,kappa={str(i):int(k) for i,k in chosen.fitted_kappa.items()},
                radius={str(i):float(r) for i,r in radius.items()},
                mixtures_per_donor=8,depths=[2000,20000],genes=500,
                status='confirmatory comparison within the same atlas; new donors, same study')
    (OUT/'design.json').write_text(json.dumps(config,indent=2))
    profiles=[]
    for donor in training:
        cols=[]
        for t in TYPES:
            ids=np.flatnonzero(meta.donor.eq(donor)&meta.cell_type.eq(t))
            s=np.asarray(counts[ids][:,features].sum(0)).ravel()+.5
            cols.append(s/s.sum())
        profiles.append(np.array(cols).T)
    center,var=prior_parameters(np.array(profiles))
    np.testing.assert_allclose(center,phi,atol=1e-10)
    log_models={}
    for label,variance in [('lognormal_moment',var),
                           ('lognormal_common_variance',np.broadcast_to(np.median(var,axis=0),var.shape).copy())]:
        log_models[label]=moment_model(center,variance,np.random.default_rng(seed_for(('unused',label))))
    np.savez_compressed(OUT/'reference.npz',phi=phi,gene_names=genes[features],variance=var)
    cases=OUT/'cases';cases.mkdir(exist_ok=True)
    rows=[];diags=[]
    for donor in test:
        rng=np.random.default_rng(seed_for(('unused_mixtures',donor)))
        pools=[np.flatnonzero(meta.donor.eq(donor)&meta.cell_type.eq(t)) for t in TYPES]
        for mix in range(8):
            n=rng.multinomial(100,rng.dirichlet(np.ones(5)))
            parts=np.stack([np.asarray(counts[rng.choice(ids,size=int(c),replace=True)][:,features].sum(0)).ravel()
                            for ids,c in zip(pools,n)])
            truth=parts.sum(1)/parts.sum()
            p=parts.sum(0)/parts.sum()
            for depth in [2000,20000]:
                y=rng.multinomial(depth,p)
                cid=str(seed_for(('unused',donor,mix,depth)))
                np.savez_compressed(cases/f'{cid}.npz',y=y,truth=truth,phi=phi,parts=parts,genes=genes[features])
                r=np.random.default_rng(seed_for(('unused_fit',cid)))
                draws,*_=laplace(y,phi,r)
                metadata=dict(donor=donor,mixture=mix,depth=depth,case_id=cid)
                rows.extend(dict(metadata,method='fixed_Laplace',**v) for v in metrics(draws,truth))
                for method,(mean,cov) in {
                    'profile_dirichlet_moment':moments(phi,10000),
                    'weak_dirichlet_moment':moments(phi,int(chosen.loc[depth,'fitted_kappa'])),
                    **log_models}.items():
                    dd,diag=fit_moments(y,mean,cov,draws.mean(0),r)
                    diags.append(dict(metadata,method=method,**diag))
                    rows.extend(dict(metadata,method=method,**v) for v in metrics(dd,truth))
                est=draws.mean(0);lo=(est-radius[depth]).clip(0,1);hi=(est+radius[depth]).clip(0,1)
                for j,t in enumerate(TYPES):
                    rows.append(dict(metadata,method='residual_calibrated',cell_type=t,truth=truth[j],
                                     estimate=est[j],mae=abs(est[j]-truth[j]),
                                     lower=lo[j],upper=hi[j],coverage=float(lo[j]<=truth[j]<=hi[j]),
                                     width=hi[j]-lo[j],interval_score=hi[j]-lo[j]+20*max(0,lo[j]-truth[j],truth[j]-hi[j])))
        print('Completed',donor,flush=True)
    pred=pd.DataFrame(rows);diag=pd.DataFrame(diags)
    assert pred.case_id.nunique()==128 and len(pred)==128*6*5
    pred.to_csv(OUT/'predictions.csv',index=False)
    diag.to_csv(OUT/'diagnostics.csv',index=False)
    cols=['coverage','mae','width','interval_score']
    macro=pred.groupby(['method','depth','donor'])[cols].mean().groupby(['method','depth']).mean()
    macro.to_csv(OUT/'metrics.csv')
    print(macro.to_string())
    print(diag.groupby(['method','depth']).passed.agg(['sum','size']))

if __name__=='__main__':
    with threadpool_limits(1):main()
