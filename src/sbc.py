"""Small prior-predictive calibration study of the actual uncertain-reference model."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import concurrent.futures
import json
import numpy as np
import pandas as pd
from reference_uncertainty import gibbs
from uncertain_vi import cavi


def one(rep):
    rng=np.random.default_rng(90000+rep)
    phi=np.full((30,3),.005)
    for j in range(3):phi[j*10:(j+1)*10,j]=.09
    phi/=phi.sum(axis=0)
    kappa=300.
    truth=rng.dirichlet(np.ones(3))
    actual=np.stack([rng.dirichlet(kappa*phi[:,j]) for j in range(3)],axis=1)
    y=rng.multinomial(3000,actual@truth)
    chains,info=gibbs(y,phi,kappa,rng,warmup=2000,draws=5000)
    samples=chains.reshape(-1,3)
    vi,vi_info=cavi(y,phi,kappa,rng)
    rows=[]
    for method,draws in [('uncertain_Gibbs',samples),('uncertain_CAVI',vi)]:
        lo,hi=np.quantile(draws,[.05,.95],axis=0)
        # Thinning reduces, but cannot prove elimination of, serial dependence.
        rankdraws=chains[:,::100,:].reshape(-1,3) if method=='uncertain_Gibbs' else draws[::25]
        for j in range(3):
            rows.append(dict(rep=rep,method=method,component=j,truth=truth[j],estimate=draws[:,j].mean(),
                             covered=bool(lo[j]<=truth[j]<=hi[j]),width=hi[j]-lo[j],
                             posterior_cdf=float(np.mean(rankdraws[:,j]<truth[j])),max_rhat=info['max_rhat'],ess=info['min_chain_ess']))
    return rows


if __name__=='__main__':
    directory=ROOT/'results/full/sbc';directory.mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        all_rows=[]
        for i,rows in enumerate(pool.map(one,range(100))):
            all_rows.extend(rows)
            if i%20==0:print('SBC',i+1,flush=True)
    frame=pd.DataFrame(all_rows);frame.to_csv(directory/'predictions.csv',index=False)
    frame.groupby('method').agg(coverage=('covered','mean'),width=('width','mean')).to_csv(directory/'summary.csv')
    (directory/'config.json').write_text(json.dumps({'seed_base':90000,'replicates':100,'types':3,'genes':30,'kappa':300,'depth':3000,
        'rank_caution':'Posterior CDF histograms use thinned correlated chains. Coverage is primary; no exact uniformity-test claim is made.'},indent=2))
