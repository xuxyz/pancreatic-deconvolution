"""Training-only interval calibration comparator and final paired summaries."""
from run_followup import OUT, BASE, metrics, read
from full_suite import ROOT, seed_for, laplace, TYPES
import numpy as np
import pandas as pd

def residual_baseline():
    inner=pd.read_csv(OUT/'inner_manifest.csv')
    rows=[]
    for r in inner.to_dict('records'):
        with np.load(OUT/'inner_cases'/f"{r['case_id']}.npz") as data:
            draws,*_=laplace(data['y'],data['phi'],np.random.default_rng(seed_for(('residual',r['case_id']))))
            rows.extend(dict(r,**m) for m in metrics(draws,data['truth']))
    val=pd.DataFrame(rows)
    # Pool components at each depth in each outer training split.
    # An absolute-error quantile is simple and includes a zero if close enough.
    val['radius']=abs(val.truth-val.estimate)
    radii=val.groupby(['outer','depth']).radius.quantile(.9,interpolation='higher').rename('radius').reset_index()
    radii.to_csv(OUT/'residual_radii.csv',index=False)
    fixed=pd.read_csv(BASE/'predictions.csv').query("scenario=='held_out_donor' and method=='fixed_Laplace'").copy()
    fixed=fixed.merge(radii,left_on=['donor','depth'],right_on=['outer','depth'],validate='many_to_one')
    fixed['lower']=(fixed.estimate-fixed.radius).clip(0,1)
    fixed['upper']=(fixed.estimate+fixed.radius).clip(0,1)
    fixed['coverage']=((fixed.lower<=fixed.truth)&(fixed.truth<=fixed.upper)).astype(float)
    fixed['width']=fixed.upper-fixed.lower
    fixed['interval_score']=fixed.width+20*np.maximum.reduce([fixed.lower-fixed.truth,fixed.truth-fixed.upper,np.zeros(len(fixed))])
    fixed['mae']=fixed.absolute_error
    fixed['method']='residual_calibrated'
    fixed.to_csv(OUT/'residual_calibrated.csv',index=False)
    print(fixed.groupby('depth')[['mae','coverage','width','interval_score']].mean())

def summary():
    original=pd.read_csv(BASE/'predictions.csv').query("scenario=='held_out_donor'").rename(columns={'absolute_error':'mae','covered':'coverage'})
    original['coverage']=pd.to_numeric(original.coverage)
    original['passed']=original.diagnostic_pass.astype('boolean').fillna(True).astype(bool)
    upper=pd.read_csv(ROOT/'results/full/final_diagnostics/upper_limits.csv')
    original=original.merge(upper[['case_id','cell_type','upper90','upper_covers']],
                            on=['case_id','cell_type'],how='left',validate='many_to_one')
    original.rename(columns={'upper_covers':'upper_cover'},inplace=True)
    original['upper_cover']=original.upper_cover.astype(float)
    original.loc[~original.method.eq('fixed_Laplace'),['upper90','upper_cover']]=np.nan
    residual=pd.read_csv(OUT/'residual_calibrated.csv');residual['passed']=True
    calibrated=pd.read_csv(OUT/'coverage_tuned_predictions.csv');calibrated['method']='coverage_tuned_Gibbs'
    lognormal=pd.read_csv(OUT/'lognormal/predictions.csv');lognormal['method']='lognormal_moment'
    homoskedastic=pd.read_csv(OUT/'lognormal_homoskedastic/predictions.csv')
    homoskedastic['method']='lognormal_common_variance'
    keys=['case_id','cell_type']
    truth=original[original.method.eq('fixed_Laplace')].set_index(keys).truth.sort_index()
    for frame in (residual,calibrated,lognormal,homoskedastic):
        matched=frame.set_index(keys).truth.sort_index()
        assert matched.index.equals(truth.index)
        np.testing.assert_allclose(matched,truth,atol=1e-12)
    allp=pd.concat([original,residual,calibrated,lognormal,homoskedastic],ignore_index=True)
    cols=['mae','coverage','width','interval_score']
    data=allp.groupby(['method','depth','donor'])[cols].mean().groupby(['method','depth']).mean()
    d=allp.groupby(['method','depth','case_id']).passed.first().groupby(['method','depth']).agg(['sum','size'])
    data=data.join(d.rename(columns={'sum':'passing_cases','size':'cases'}))
    data.to_csv(OUT/'comparison.csv')
    print(data.to_string())
    # Restrict all methods to same passing cases, retaining donor averages.
    good=allp.groupby(['depth','case_id']).passed.all().rename('common_pass')
    joined=allp.join(good,on=['depth','case_id'])
    passing=joined[joined.common_pass].groupby(['method','depth','donor'])[cols].mean().groupby(['method','depth']).mean()
    passing.to_csv(OUT/'comparison_common_passing.csv')
    good.reset_index().groupby('depth').common_pass.agg(['sum','size']).to_csv(OUT/'common_passing_counts.csv')
    # Paired donor bootstrap for each method against fixed reference.
    per=allp.groupby(['method','depth','donor'])[cols].mean().reset_index()
    fixed=per[per.method.eq('fixed_Laplace')].drop(columns='method')
    paired=per.merge(fixed,on=['depth','donor'],suffixes=('','_fixed'))
    rng=np.random.default_rng(4762)
    results=[]
    for (method,depth),g in paired.groupby(['method','depth']):
        assert len(g)==24
        idx=rng.integers(0,24,(10000,24))
        for col in cols:
            v=(g[col]-g[col+'_fixed']).to_numpy()
            lo,hi=np.quantile(v[idx].mean(1),[.025,.975])
            results.append(dict(method=method,depth=depth,metric=col,delta=v.mean(),lower=lo,upper=hi))
    pd.DataFrame(results).to_csv(OUT/'paired_bootstrap.csv',index=False)
    boundary=[]
    for (method,depth),g in allp.dropna(subset=['upper90']).groupby(['method','depth']):
        for kind,p in [('all',g),('zero',g[g.truth.eq(0)]),('positive',g[g.truth.gt(0)])]:
            boundary.append(dict(method=method,depth=depth,group=kind,components=len(p),
                coverage_upper=p.upper_cover.mean(),median_upper=p.upper90.median(),p90_upper=p.upper90.quantile(.9)))
    pd.DataFrame(boundary).to_csv(OUT/'upper_bound_comparison.csv',index=False)

if __name__=='__main__':
    import sys
    if sys.argv[-1]=='summary':summary()
    else:residual_baseline()
