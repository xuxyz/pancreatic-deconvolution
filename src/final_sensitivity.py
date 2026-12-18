"""Matched Gaussian inference control, positive-fraction and paired summaries.

Use identical held-out cases and the same moment-based inference as the
log-normal model, with analytic Dirichlet reference moments. This isolates the
effect of the profile distribution within the same inference approximation.
"""
from full_suite import ROOT, seed_for, laplace
from run_followup import metrics
from lognormal_deconvolution import fit_moments
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd

BASE = ROOT / 'results/full/islet48_main'
FOL = ROOT / 'results/full/followup'
OUT = FOL / 'final_sensitivity'


def moments(phi, kappa):
    """Exact mean and covariance of each independent Dirichlet column."""
    p = phi[:-1].T
    covariance = np.array([(np.diag(col)-np.outer(col,col))/(1+kappa) for col in p])
    return phi, covariance


def one(task):
    row, kappa, method = task
    path = OUT / f"{row['case_id']}_{method}.json"
    if path.exists():
        return
    with threadpool_limits(1):
        with np.load(BASE / 'cases' / f"{row['case_id']}.npz") as case:
            y, phi, truth = case['y'], case['phi'], case['truth']
        # Match the seed and preliminary estimate of the log-normal model.
        rng = np.random.default_rng(seed_for(('lognormal',row['case_id'])))
        fixed, *_ = laplace(y,phi,rng)
        mean,cov = moments(phi,kappa)
        draws, diag = fit_moments(y,mean,cov,fixed.mean(0),rng)
        rec = dict(row, method=method, fitted_kappa=kappa, **diag,
                   predictions=metrics(draws,truth))
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(rec))
        temp.replace(path)


def load_predictions():
    frames = []
    original = pd.read_csv(BASE / 'predictions.csv').query("scenario=='held_out_donor'").copy()
    original = original.rename(columns={'absolute_error':'mae','covered':'coverage'})
    original['coverage'] = pd.to_numeric(original.coverage)
    frames.append(original)
    for path,method in [
        ('coverage_tuned_predictions.csv','coverage_tuned_Gibbs'),
        ('lognormal/predictions.csv','lognormal_moment'),
        ('lognormal_homoskedastic/predictions.csv','lognormal_common_variance'),
        ('residual_calibrated.csv','residual_calibrated'),
        ('final_sensitivity/dirichlet_moment_predictions.csv','')
    ]:
        frame = pd.read_csv(FOL/path)
        if method:
            frame['method'] = method
        frames.append(frame)
    keep=['case_id','donor','depth','method','cell_type','truth','estimate','mae','coverage','width','interval_score']
    allp = pd.concat([f[keep] for f in frames],ignore_index=True)
    key=['case_id','cell_type']
    truth=original[original.method.eq('fixed_Laplace')].set_index(key).truth.sort_index()
    for method,frame in allp.groupby('method'):
        actual=frame.set_index(key).truth.sort_index()
        assert actual.index.equals(truth.index), method
        np.testing.assert_allclose(actual,truth,atol=1e-12)
    return allp


def summarize():
    rows=[]; diagnostics=[]
    for path in OUT.glob('*.json'):
        rec=json.loads(path.read_text())
        vals=rec.pop('predictions')
        diagnostics.append(rec)
        rows.extend(dict(rec,**v) for v in vals)
    pred=pd.DataFrame(rows)
    diag=pd.DataFrame(diagnostics)
    assert len(diag)==768 and not diag.duplicated(['case_id','method']).any()
    pred.to_csv(OUT/'dirichlet_moment_predictions.csv',index=False)
    diag.to_csv(OUT/'dirichlet_moment_diagnostics.csv',index=False)
    allp=load_predictions()
    columns=['mae','coverage','width','interval_score']
    per=allp.groupby(['method','depth','donor'])[columns].mean()
    macro=per.groupby(['method','depth']).mean()
    macro.to_csv(OUT/'comparison.csv')
    print(macro.to_string())
    print('Gaussian Dirichlet diagnostic passes')
    print(diag.groupby(['method','depth']).passed.agg(['sum','size']))
    # Every donor retains at least one positive component. Donor macro
    # averaging prevents mixtures from becoming independent replicates.
    positive=allp[allp.truth.gt(0)].groupby(['method','depth','donor'])[columns].mean()
    positive.groupby(['method','depth']).mean().to_csv(OUT/'positive_macro.csv')
    allp.groupby(['method','depth','donor','cell_type'])[columns].mean().groupby(
        ['method','depth','cell_type']).mean().to_csv(OUT/'by_type.csv')
    contrasts=[
        ('lognormal_moment','profile_dirichlet_moment'),
        ('lognormal_moment','tuned_dirichlet_moment'),
        ('lognormal_common_variance','tuned_dirichlet_moment'),
        ('lognormal_moment','lognormal_common_variance'),
        ('profile_dirichlet_moment','uncertain_Gibbs'),
        ('tuned_dirichlet_moment','coverage_tuned_Gibbs')
    ]
    rng=np.random.default_rng(4762)
    pairs=[]
    for a,b in contrasts:
        for depth in [2000,20000]:
            delta=per.loc[(a,depth)]-per.loc[(b,depth)]
            assert len(delta)==24
            idx=rng.integers(0,24,(10000,24))
            for col in columns:
                d=delta[col].to_numpy()
                lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
                pairs.append(dict(method=a,comparison=b,depth=depth,metric=col,
                                  delta=d.mean(),lower=lo,upper=hi))
    pd.DataFrame(pairs).to_csv(OUT/'paired_bootstrap.csv',index=False)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cases=pd.read_csv(BASE/'cases.csv').query("scenario=='held_out_donor'")
    selected=pd.read_csv(FOL/'selected_kappa.csv').set_index(['outer','depth']).kappa
    tasks=[]
    for row in cases.to_dict('records'):
        tasks.append((row,int(row['kappa']),'profile_dirichlet_moment'))
        tasks.append((row,int(selected.loc[(row['donor'],row['depth'])]),'tuned_dirichlet_moment'))
    with ProcessPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(one,tasks),1):
            if i%96==0:print('Fitted',i,'of',len(tasks),flush=True)
    summarize()
