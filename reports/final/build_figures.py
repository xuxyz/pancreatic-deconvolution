"""Generate vector figures and the main table from the completed experiments."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE=ROOT/'results/full'
FOL=BASE/'followup'
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,
                     'xtick.labelsize':8.5,'ytick.labelsize':8.5,
                     'legend.fontsize':8.5,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=200,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def workflow():
    fig,ax=plt.subplots(figsize=(5.5,1.15))
    ax.set(xlim=(0,10),ylim=(0,2));ax.axis('off')
    boxes=[(.05,1.12,2.28,.76,'Annotated cells\n32 atlas donors'),
           (3.18,1.12,2.85,.76,'Reference donors\nSelect genes and prior'),
           (3.18,.12,2.85,.76,'Held-out donor\nSimulate mixtures'),
           (6.87,1.12,3.05,.76,'Fit deconvolution\nPredict RNA fractions'),
           (6.87,.12,3.05,.76,'Compare with truth\nError and coverage')]
    for x,y,w,h,t in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035',fc='#edf3f7',ec='#466f83',lw=.8))
        ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
    for a,b in [((2.36,1.49),(3.13,1.49)),((2.36,1.4),(3.13,.5)),((6.07,1.49),(6.83,1.49)),
                ((6.07,.54),(6.83,1.23)),((6.07,.5),(6.83,.5)),((8.4,1.07),(8.4,.92))]:
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','lw':.9,'color':'#465762'})
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    save(fig,'workflow')

def controls():
    d=pd.read_csv(BASE/'islet48_main/metrics_macro.csv')
    fig,axs=plt.subplots(1,2,figsize=(5.5,2.0))
    for key,name,color,mark in [('model_matched','Model-matched','#278a69','o'),
                    ('same_donor','Same donor','#da8c24','s'),('held_out_donor','Unseen donor','#346a97','D')]:
        sub=d[(d.scenario==key)&(d.method=='fixed_Laplace')].sort_values('depth')
        for ax,col in zip(axs,['coverage','mae']):
            ax.plot([0,1],100*sub[col],marker=mark,color=color,label=name,lw=1.7,ms=4.5)
    for ax,label in zip(axs,['90% coverage (%)','MAE (percentage points)']):
        ax.set(xticks=[0,1],xticklabels=['2k','20k'],xlabel='Panel UMIs',ylabel=label,xlim=(-.12,1.12))
        ax.grid(axis='y',alpha=.2)
    axs[0].set_ylim(0,100);axs[0].axhline(90,c='black',ls='--',lw=.85)
    axs[1].set_ylim(0,3.3)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.02))
    fig.tight_layout(rect=[0,0,1,.78],w_pad=1.4)
    save(fig,'controls')

def spread():
    data=pd.read_csv(BASE/'final_diagnostics/donor_spread.csv')
    fig,axs=plt.subplots(1,2,figsize=(5.5,2.2),sharex=True,sharey=True)
    for ax,(t,g),marker in zip(axs,data.groupby('cell_type'),['GCG','INS']):
        shown=g[(g.mean_share>0)&(g.observed_sd>0)].sort_values('mean_share')
        ax.scatter(shown.mean_share,shown.observed_sd,s=7,c='#386e8b',alpha=.65,edgecolors='none',label='Observed')
        ax.plot(shown.mean_share,shown.predicted_sd,c='#222222',ls='--',lw=1.1,label=r'Dirichlet $\kappa=10^4$')
        p=shown[shown.gene.eq(marker)].iloc[0]
        ax.scatter(p.mean_share,p.observed_sd,c='#a84827',s=26,zorder=3)
        ax.annotate(f'{marker} {p.sd_ratio:.1f}×',(p.mean_share,p.observed_sd),xytext=(-6,2),
                    textcoords='offset points',ha='right',color='#a84827',fontsize=8.5)
        ax.set(xscale='log',yscale='log',xlim=(1e-8,1),ylim=(5e-8,.25),
               title=t.capitalize()+' cells',xlabel='Mean gene share')
        ax.set_xticks([1e-8,1e-6,1e-4,1e-2,1])
        ax.grid(which='major',alpha=.15)
    axs[0].set_ylabel('Across-donor SD')
    axs[0].legend(loc='lower right',frameon=False,fontsize=8)
    fig.tight_layout(w_pad=.6)
    save(fig,'donor_spread')

def tradeoff():
    data=pd.read_csv(FOL/'final_validation_table.csv')
    data=data[data.panel.str.startswith('A.') & data.depth.eq(20000)]
    fig,ax=plt.subplots(figsize=(5.5,2.05))
    styles={
        'fixed_Laplace':('Fixed','#62717b','o',(12,-4)),
        'uncertain_Gibbs':('Dirichlet','#426da3','s',(12,6)),
        'uncertain_CAVI':('Mean-field VI','#8e6db0','D',(7,-5)),
        'coverage_tuned_Gibbs':('Tuned Gibbs','#d68d27','s',(6,0)),
        'weak_dirichlet_moment':('Weak Dirichlet','#9b5227','^',(-3,-15)),
        'lognormal_moment':('Gene-specific','#127f72','o',(6,6)),
        'lognormal_common_variance':('Common variance','#61a9a2','o',(6,-11)),
        'residual_calibrated':('Empirical','#a13d59','^',(-8,7))
    }
    for method,(label,c,marker,offset) in styles.items():
        r=data[data.method.eq(method)].iloc[0]
        x,y=100*r.width,100*r.coverage
        ax.scatter(x,y,color=c,marker=marker,s=35,zorder=3)
        ax.annotate(label,(x,y),xytext=offset,textcoords='offset points',fontsize=8.2,
                    ha='right' if offset[0]<-4 else 'left',va='center',color=c)
    ax.axhline(90,c='#333333',lw=.85,ls='--')
    ax.set(xlim=(0,18.4),ylim=(-4,105),xlabel='Mean interval width (percentage points)',
           ylabel='Coverage (%)')
    ax.grid(alpha=.18)
    fig.tight_layout()
    save(fig,'tradeoff')

def table():
    d=pd.read_csv(FOL/'final_validation_table.csv')
    a=d[d.panel.str.startswith('A.')]
    labels=[('simplex_LS','Simplex least squares'),('fixed_Laplace','Fixed Laplace'),
            ('uncertain_Gibbs','Dirichlet Gibbs'),('uncertain_CAVI','Dirichlet mean-field VI'),
            ('coverage_tuned_Gibbs','Coverage-tuned Gibbs'),('weak_dirichlet_moment','Weak Dirichlet moments'),
            ('lognormal_moment','Gene-specific log-normal'),('lognormal_common_variance','Common-variance log-normal'),
            ('residual_calibrated','Empirical error intervals')]
    rows=[]
    for name,label in labels:
        sub=a[a.method.eq(name)].sort_values('depth')
        vals=[]
        for col,digits,scale in [('mae',2,100),('coverage',1,100),('width',2,100),('interval_score',1,100)]:
            v=sub[col].to_numpy()
            vals.append('--' if np.isnan(v).all() else '/'.join(f'{x*scale:.{digits}f}' for x in v))
        rows.append(label+' & '+' & '.join(vals)+r' \\')
    rows.append(r'\midrule')
    rows.append(r'\multicolumn{5}{l}{\textit{B. Matched Baron subset (4 donors)}} \\')
    b=d[d.panel.str.startswith('B.')]
    for name,label in [('fixed_Laplace','Fixed Laplace'),('BayesPrism_first','BayesPrism initial'),('BayesPrism_final','BayesPrism updated')]:
        values=b[b.method.eq(name)].sort_values('depth').mae
        rows.append(label+' & '+' & '.join(['/'.join(f'{x*100:.2f}' for x in values),'--','--','--'])+r' \\')
    (OUT/'table1_rows.tex').write_text('\n'.join(rows)+'\n')

if __name__=='__main__':
    workflow();controls();spread();tradeoff();table()
