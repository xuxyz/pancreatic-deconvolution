"""Compile experiments, paired donor bootstrap comparisons, diagnostics and figures."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import hashlib
import importlib.metadata
import json
import platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from full_suite import summarize,TYPES
BASE=ROOT/'results/full'
FIG=BASE/'figures';FIG.mkdir(exist_ok=True)
COLORS={'fixed_Laplace':'#4477aa','uncertain_Gibbs':'#228833','uncertain_CAVI':'#cc6677'}


def save(fig,name):
    fig.tight_layout()
    for fmt in ['png','svg']:fig.savefig(FIG/f'{name}.{fmt}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def bayesprism():
    folder=BASE/'r_comparisons';rows=[]
    for path in sorted(folder.glob('*/theta_final.csv')):
        group=path.parent;cases=pd.read_csv(group/'cases.csv').set_index('case_id')
        for version in ['first','final']:
            result=pd.read_csv(group/f'theta_{version}.csv',index_col=0)
            for cid,est in result.iterrows():
                case=cases.loc[cid].to_dict()
                truth=np.load(BASE/'baron_main/cases'/f'{cid}.npz')['truth']
                for j,t in enumerate(TYPES):
                    rows.append(dict(case,case_id=cid,cell_type=t,method='BayesPrism_'+version,
                                     truth=truth[j],estimate=est[t],absolute_error=abs(est[t]-truth[j])))
    if not rows:return
    pred=pd.DataFrame(rows);pred.to_csv(folder/'predictions.csv',index=False)
    main=pd.read_csv(BASE/'baron_main/predictions.csv')
    matched=main[main.case_id.isin(pred.case_id)]
    combined=pd.concat([pred,matched],ignore_index=True)
    combined.groupby(['scenario','method','depth','donor']).absolute_error.mean().reset_index().to_csv(folder/'metrics_by_donor.csv',index=False)
    combined.groupby(['scenario','method','depth']).absolute_error.mean().reset_index().to_csv(folder/'matched_mae.csv',index=False)


def diagnostic_and_common(name):
    folder=BASE/name
    pred=pd.read_csv(folder/'predictions.csv');diag=pd.read_csv(folder/'diagnostics.csv')
    if not len(diag):return
    gibbs=diag[diag.method.str.contains('Gibbs')].copy()
    gibbs['failed']=~gibbs.diagnostic_pass.astype(str).str.lower().eq('true')
    gibbs.groupby(['scenario','method','depth']).agg(fits=('case_id','size'),failed=('failed','sum'),
        max_rhat=('max_rhat','max'),min_chain_ess=('min_chain_ess','min')).to_csv(folder/'sampling_screen.csv')
    passed=gibbs[(~gibbs.failed)&gibbs.method.eq('uncertain_Gibbs')].case_id.unique()
    common=pred[pred.case_id.isin(passed)&pred.method.isin(['fixed_Laplace','uncertain_Gibbs','uncertain_CAVI','simplex_LS'])]
    if len(common):
        grouped=common.groupby(['scenario','method','depth','donor']).agg(mae=('absolute_error','mean'),coverage=('covered','mean'),width=('width','mean'),n=('truth','size')).reset_index()
        grouped.to_csv(folder/'metrics_common_passing_cases_by_donor.csv',index=False)
        grouped.groupby(['scenario','method','depth']).agg(mae=('mae','mean'),coverage=('coverage','mean'),width=('width','mean'),n_donors=('donor','nunique')).to_csv(folder/'metrics_common_passing_cases.csv')
    positive=pred[pred.truth.gt(0)].groupby(['scenario','method','depth','donor']).agg(
        mae=('absolute_error','mean'),coverage=('covered','mean'),width=('width','mean'),n=('truth','size')).reset_index()
    positive.to_csv(folder/'metrics_positive_by_donor.csv',index=False)
    positive.groupby(['scenario','method','depth']).agg(mae=('mae','mean'),coverage=('coverage','mean'),width=('width','mean')).to_csv(folder/'metrics_positive_macro.csv')
    # Individual-case diagnostics remain available; selection on passing fits can bias summaries.


def bootstrap_islet():
    data=pd.read_csv(BASE/'islet48_main/metrics_by_donor.csv')
    data=data[data.scenario.eq('held_out_donor')]
    rng=np.random.default_rng(54321);rows=[]
    for depth in sorted(data.depth.unique()):
        sub=data[data.depth.eq(depth)]
        for metric in ['mae','coverage','width','interval_score']:
            pivot=sub.pivot(index='donor',columns='method',values=metric)
            for method in ['uncertain_Gibbs','uncertain_CAVI']:
                delta=(pivot[method]-pivot.fixed_Laplace).dropna().to_numpy()
                draws=rng.choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
                lo,hi=np.quantile(draws,[.025,.975])
                rows.append(dict(depth=depth,metric=metric,method=method,delta=float(delta.mean()),lower=lo,upper=hi,n_donors=len(delta)))
    pd.DataFrame(rows).to_csv(BASE/'islet48_main/paired_donor_bootstrap.csv',index=False)


def figures():
    fig,axes=plt.subplots(2,3,figsize=(11,6.5))
    for i,(name,label) in enumerate([('baron_main','Baron: 4 donors'),('islet48_main','Islet atlas: 24 evaluation donors')]):
        data=pd.read_csv(BASE/name/'metrics_macro.csv')
        sub=data[data.scenario.eq('held_out_donor')]
        for method,color in COLORS.items():
            ss=sub[sub.method.eq(method)]
            for j,col in enumerate(['mae','coverage','width']):
                axes[i,j].plot(ss.depth,ss[col],'o-',label=method.replace('_',' '),color=color)
                axes[i,j].set_xscale('log');axes[i,j].set_xlabel('Selected-gene UMIs')
        axes[i,0].set_ylabel(label+'\nMean absolute RNA error');axes[i,1].set_ylabel('90% interval coverage');axes[i,2].set_ylabel('Mean interval width')
        axes[i,0].set_ylim(bottom=0);axes[i,2].set_ylim(bottom=0)
        axes[i,1].set_ylim(0,1);axes[i,1].axhline(.9,ls='--',color='k',lw=1)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('All fits shown; consult sampling-screen tables for flagged Gibbs fits',fontsize=12)
    save(fig,'main_comparison')
    data=pd.read_csv(BASE/'islet48_main/metrics_by_donor.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,depth in zip(axes,[2000,20000]):
        sub=data[data.scenario.eq('held_out_donor')&data.depth.eq(depth)]
        for method,color in COLORS.items():
            ss=sub[sub.method.eq(method)].sort_values('donor')
            ax.scatter(range(len(ss)),ss.coverage,s=15,color=color,label=method.replace('_',' '))
        ax.axhline(.9,ls='--',color='k',lw=1);ax.set(xlabel='Donor index',ylabel='90% interval coverage',ylim=(0,1.02),title=f'{depth:,} selected-gene UMIs')
    axes[0].legend(fontsize=7);save(fig,'donor_variability')
    sbc=pd.read_csv(BASE/'sbc/predictions.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for ax,method in zip(axes,['uncertain_Gibbs','uncertain_CAVI']):
        values=sbc[sbc.method.eq(method)]
        ax.hist(values.posterior_cdf,bins=np.linspace(0,1,11),alpha=.8,color=COLORS[method])
        ax.axhline(len(values)/10,color='k',ls='--',lw=1)
        ax.set(xlabel='Posterior CDF at simulated truth',ylabel='Component estimates',title=method.replace('_',' '))
    fig.suptitle('Prior-predictive check: 100 simulations; components are dependent',fontsize=11)
    save(fig,'sbc_rank_diagnostics')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for name,label in [('baron_g100','100 genes'),('baron_main','500 genes'),('baron_g1000','1,000 genes')]:
        data=pd.read_csv(BASE/name/'predictions.csv')
        data=data[data.scenario.eq('held_out_donor')&data.method.eq('uncertain_Gibbs')&data.seed.eq(4762)&(data.mixture<3)]
        for ax,depth in zip(axes,[2000,20000]):
            ss=data[data.depth.eq(depth)]
            ax.scatter(ss.width.mean(),ss.covered.mean(),s=60,label=label)
            ax.set(xlabel='Mean 90% interval width',ylabel='Coverage',ylim=(0,1),title=f'{depth:,} UMIs')
            ax.axhline(.9,ls='--',color='k',lw=1)
    axes[0].legend(fontsize=8);fig.suptitle('Exploratory gene-panel sensitivity: targets change with the gene panel',fontsize=11)
    save(fig,'gene_panel_sensitivity')
    data=pd.read_csv(BASE/'baron_main/predictions.csv')
    data=data[data.scenario.eq('held_out_donor')&(data.mixture<3)]
    methods=['fixed_Laplace','uncertain_Gibbs','uncertain_Gibbs_kappa100','uncertain_Gibbs_kappa10000']
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for ax,depth in zip(axes,[2000,20000]):
        for method in methods:
            ss=data[data.method.eq(method)&data.depth.eq(depth)]
            if len(ss):ax.scatter(ss.width.mean(),ss.covered.mean(),s=60,label=method.replace('uncertain_Gibbs','Gibbs'))
        ax.axhline(.9,color='k',ls='--',lw=1);ax.set(xlabel='Mean interval width',ylabel='Coverage',ylim=(0,1),title=f'{depth:,} UMIs')
    axes[0].legend(fontsize=7);fig.suptitle('Prior-strength sensitivity; flagged chains remain visible',fontsize=11)
    save(fig,'prior_strength')
    panels=[]
    for name,scenarios in [('baron_main',['gene_bias']),('simbu',['simbu_unscaled','simbu_beta_rna_x2']),('cross_study',['cross_study'])]:
        d=pd.read_csv(BASE/name/'metrics_macro.csv');panels.extend([(s,d[d.scenario.eq(s)]) for s in scenarios])
    fig,axes=plt.subplots(1,len(panels),figsize=(12,3.5),sharey=True)
    for ax,(scenario,data) in zip(axes,panels):
        for method,color in COLORS.items():
            ss=data[data.method.eq(method)];ax.plot(ss.depth,ss.coverage,'o-',color=color,label=method.replace('_',' '))
        ax.set_xscale('log');ax.axhline(.9,color='k',ls='--',lw=1)
        ax.set(title=scenario.replace('_',' '),xlabel='Selected-gene UMIs',ylim=(0,1))
    axes[0].set_ylabel('90% interval coverage');axes[0].legend(fontsize=6)
    fig.suptitle('Different sensitivity arms; they are not isolated estimates of one protocol effect',fontsize=11)
    save(fig,'protocol_sensitivity')
    # Exact prior-predictive expression variance calculation from the theory note.
    theta=np.array([.2,.3,.5]);phi=np.full((30,3),.005)
    for j in range(3):phi[j*10:(j+1)*10,j]=.09
    phi/=phi.sum(axis=0);p=phi@theta;kappa=300.
    trace_v=sum(theta[j]**2*(1-np.sum(phi[:,j]**2))/(kappa+1) for j in range(3))
    depth=np.logspace(2,6,100);fixed=(1-np.sum(p*p))/depth
    fig,ax=plt.subplots(figsize=(5.5,3.5))
    ax.loglog(depth,fixed,label='Fixed profiles');ax.loglog(depth,fixed+(1-1/depth)*trace_v,label='Dirichlet profile uncertainty')
    ax.set(xlabel='Sequencing depth L',ylabel='Trace of Cov(y/L)',title='Analytic prior-predictive expression variance')
    ax.legend(fontsize=8);save(fig,'theory_variance_floor')


def main():
    names=['baron_main','islet48_main','simbu','cross_study','baron_g100','baron_g1000']
    for name in names:
        summarize(BASE/name);diagnostic_and_common(name)
    bayesprism();bootstrap_islet();figures()
    # Unit of resampling for prior-predictive coverage is an independent simulated dataset.
    d=pd.read_csv(BASE/'sbc/predictions.csv');rng=np.random.default_rng(54322);sbc_rows=[]
    for method,group in d.groupby('method'):
        values=group.groupby('rep').covered.mean().to_numpy()
        b=rng.choice(values,size=(10000,len(values))).mean(axis=1)
        sbc_rows.append(dict(method=method,coverage=values.mean(),lower=np.quantile(b,.025),upper=np.quantile(b,.975),simulations=len(values)))
    pd.DataFrame(sbc_rows).to_csv(BASE/'sbc/replicate_bootstrap.csv',index=False)
    packages=['numpy','pandas','scipy','scikit-learn','matplotlib','h5py']
    manifest={'python':platform.python_version(),'platform':platform.platform(),
              'packages':{p:importlib.metadata.version(p) for p in packages},
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'src').glob('*')) if p.is_file()}}
    (BASE/'software_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
