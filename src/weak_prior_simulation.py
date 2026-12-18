"""Check the weak Dirichlet moment approximation under its own generative model."""
from full_suite import ROOT,seed_for,laplace
from run_followup import metrics
from final_sensitivity import moments
from lognormal_deconvolution import fit_moments
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

FOL=ROOT/'results/full/followup'
OUT=FOL/'weak_prior_sensitivity'

def main():
    phi=np.load(FOL/'unused_donors/reference.npz')['phi']
    rows=[]
    for kappa in [10,30,100]:
        mean,cov=moments(phi,kappa)
        for depth in [2000,20000]:
            for replicate in range(100):
                rng=np.random.default_rng(seed_for(('weak_model_matched',kappa,depth,replicate)))
                sampled=np.stack([rng.dirichlet(kappa*p) for p in phi.T],axis=1)
                theta=rng.dirichlet(np.ones(5))
                y=rng.multinomial(depth,sampled@theta)
                pilot,*_=laplace(y,phi,rng)
                samples,diag=fit_moments(y,mean,cov,pilot.mean(0),rng)
                rows.extend(dict(kappa=kappa,depth=depth,replicate=replicate,**diag,**v)
                            for v in metrics(samples,theta))
    pred=pd.DataFrame(rows)
    pred.to_csv(OUT/'model_matched_predictions.csv',index=False)
    cols=['mae','coverage','width','interval_score']
    scores=pred.groupby(['kappa','depth'])[cols].mean()
    scores['passes']=pred.groupby(['kappa','depth','replicate']).passed.first().groupby(['kappa','depth']).sum()
    scores.to_csv(OUT/'model_matched_metrics.csv')
    print(scores.to_string())

if __name__=='__main__':
    with threadpool_limits(1):main()
