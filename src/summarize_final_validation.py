"""Produce compact tables and donor-level confidence intervals for final checks."""
from full_suite import ROOT
import numpy as np
import pandas as pd

FOL=ROOT/'results/full/followup'

def main():
    original=pd.read_csv(FOL/'final_table1.csv')
    matched=pd.read_csv(FOL/'final_sensitivity/comparison.csv')
    matched=matched[matched.method.isin(['profile_dirichlet_moment','tuned_dirichlet_moment'])].copy()
    matched['panel']='A. Atlas (24 donors, 192 mixtures per depth)'
    matched['passing_cases']=matched['cases']=192
    weak=pd.read_csv(FOL/'weak_prior_sensitivity/metrics.csv')
    weak['method']='weak_dirichlet_moment'
    weak['panel']=matched.panel.iloc[0]
    weak['passing_cases']=weak['cases']=192
    extra=pd.read_csv(FOL/'unused_donors/metrics.csv')
    extra['panel']='C. Additional atlas holdout (8 donors, 64 mixtures per depth)'
    extra['passing_cases']=extra['cases']=64
    table=pd.concat([original,matched,weak,extra],ignore_index=True)
    table.sort_values(['panel','method','depth']).to_csv(FOL/'final_validation_table.csv',index=False)

    rng=np.random.default_rng(4762)
    rows=[]
    hold=pd.read_csv(FOL/'unused_donors/predictions.csv')
    weak_pred=pd.read_csv(FOL/'weak_prior_sensitivity/predictions.csv')
    weak_pred['method']='weak_dirichlet_moment'
    fixed=pd.read_csv(ROOT/'results/full/islet48_main/predictions.csv').query(
        "scenario=='held_out_donor' and method=='fixed_Laplace'").rename(
        columns={'absolute_error':'mae','covered':'coverage'})
    fixed['coverage']=pd.to_numeric(fixed.coverage)
    keys=['case_id','cell_type']
    a=weak_pred.set_index(keys).truth.sort_index()
    b=fixed.set_index(keys).truth.sort_index()
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a,b,atol=1e-12)
    cols=['case_id','donor','depth','cell_type','truth','method','mae','coverage','width','interval_score']
    original=pd.concat([fixed[cols],weak_pred[cols]],ignore_index=True)
    for cohort,frame in [('unused_donors',hold),('original_24',original)]:
        per=frame.groupby(['method','depth','donor'])[['coverage','mae','width','interval_score']].mean()
        for method in frame.method.unique():
            if method=='fixed_Laplace':continue
            for depth in [2000,20000]:
                delta=per.loc[(method,depth)]-per.loc[('fixed_Laplace',depth)]
                ix=rng.integers(0,len(delta),(10000,len(delta)))
                for metric in delta:
                    v=delta[metric].to_numpy()
                    lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
                    rows.append(dict(cohort=cohort,method=method,depth=depth,
                        metric=metric,delta=v.mean(),lower=lo,upper=hi,donors=len(v)))
    pd.DataFrame(rows).to_csv(FOL/'additional_paired_bootstrap.csv',index=False)

    profile = pd.read_csv(FOL/'final_sensitivity/dirichlet_moment_predictions.csv')
    profile = profile[profile.method.eq('profile_dirichlet_moment')]
    paired = weak_pred.merge(profile,on=keys,suffixes=('_tuned','_profile'),validate='one_to_one')
    np.testing.assert_allclose(paired.truth_tuned,paired.truth_profile)
    matched=[]
    for depth, group in paired.groupby('depth_tuned'):
        rng=np.random.default_rng(4762)
        for metric in ['coverage','mae','width','interval_score']:
            delta=(group[metric+'_tuned']-group[metric+'_profile']).groupby(group.donor_tuned).mean().to_numpy()
            lo,hi=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
            matched.append(dict(depth=depth,metric=metric,delta=delta.mean(),lower=lo,upper=hi,donors=len(delta)))
    pd.DataFrame(matched).to_csv(FOL/'matched_tuning_bootstrap.csv',index=False)

if __name__=='__main__':
    main()
