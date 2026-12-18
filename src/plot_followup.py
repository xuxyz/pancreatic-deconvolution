"""Calibration figures and matched method comparisons."""
from full_suite import ROOT
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT=ROOT/'results/full/followup'
LABELS={
 'fixed_Laplace':'Fixed reference','uncertain_Gibbs':'Profile-tuned Dirichlet',
 'coverage_tuned_Gibbs':'Coverage-tuned Dirichlet','uncertain_CAVI':'Mean-field VI',
 'lognormal_moment':'Gene-specific log-normal','lognormal_common_variance':'Common-variance log-normal',
 'residual_calibrated':'Empirical error intervals','simplex_LS':'Simplex least squares'}
COLORS=['#697783','#4c78a8','#e18b2c','#8c6bb1','#138678','#57a5a0','#ad4e57']

def main():
    data=pd.read_csv(OUT/'comparison.csv')
    original=pd.read_csv(ROOT/'results/full/final_diagnostics/table1.csv')
    panel_b=original[original.panel.str.startswith('B.')].copy()
    panel_a=data.copy()
    panel_a['panel']='A. Atlas (24 donors, 192 mixtures per depth)'
    pd.concat([panel_a,panel_b],ignore_index=True).to_csv(OUT/'final_table1.csv',index=False)
    data=data[data.method.ne('simplex_LS')]
    order=[k for k in LABELS if k!='simplex_LS']
    fig,axs=plt.subplots(1,3,figsize=(8.2,3.5))
    for i,(method,color) in enumerate(zip(order,COLORS)):
        subset=data[data.method.eq(method)].sort_values('depth')
        for ax,metric in zip(axs,['coverage','mae','width']):
            ax.plot([0,1],subset[metric]*100,marker='o',markersize=4.5,
                    linewidth=1.5,label=LABELS[method],color=color)
    for ax,title in zip(axs,['Coverage (%)','Mean absolute error (pp)','Mean interval width (pp)']):
        ax.set(title=title,xticks=[0,1],xticklabels=['2k','20k'])
        ax.set_xlabel('Selected-gene UMIs')
        ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right']].set_visible(False)
    axs[0].axhline(90,color='black',lw=1,ls='--')
    axs[0].set_ylim(0,100)
    axs[1].set_ylim(0,3.5)
    axs[2].set_ylim(bottom=0)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8,frameon=False)
    fig.tight_layout(rect=[0,.19,1,1])
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'followup_comparison.{ext}',dpi=220)
    plt.close(fig)

    s=pd.read_csv(OUT/'inner_scores.csv')
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.65))
    # All validation results include the flagged cases. The pass fractions
    # are shown separately to indicate what enters hyperparameter selection.
    for depth,color in [(2000,'#4c78a8'),(20000,'#d17b28')]:
        p=s[s.depth.eq(depth)].groupby('kappa').agg(coverage=('coverage','mean'),passed=('sum','sum'),total=('size','sum'))
        axs[0].plot(p.index,100*p.coverage,marker='o',color=color,label=f'{depth:,} UMIs')
        axs[1].plot(p.index,100*p.passed/p.total,marker='o',color=color)
    for ax,title in zip(axs,['Inner-fold coverage (%)','Gibbs diagnostic pass rate (%)']):
        ax.set(xscale='log',xlabel='Dirichlet concentration $\\kappa$',title=title,ylim=(0,102))
        ax.set_xticks([300,1000,3000,10000],['300','1k','3k','10k'])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.25)
    axs[0].axhline(90,ls='--',color='black',lw=1)
    axs[0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'kappa_calibration.{ext}',dpi=220)
    plt.close(fig)

if __name__=='__main__':main()
