"""Census and PCA for the independent atlas; capped PCA data are labelled explicitly."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    source=ROOT/'data/external/islet48_processed';out=ROOT/'results/full/islet48_eda';out.mkdir(exist_ok=True)
    cells=pd.read_csv(source/'cells.csv',keep_default_na=False)
    allcells=pd.read_csv(source/'full_cell_metadata.csv',keep_default_na=False)
    x=sparse.load_npz(source/'counts.npz').astype(np.float32)
    total=np.asarray(x.sum(axis=1)).ravel();n=sparse.diags(1e4/total)@x;n.data=np.log1p(n.data)
    mean=np.asarray(n.mean(axis=0)).ravel();variance=np.asarray(n.power(2).mean(axis=0)).ravel()-mean**2
    features=np.argsort(variance)[-2000:]
    model=PCA(n_components=2,svd_solver='randomized',random_state=481126)
    scores=model.fit_transform(n[:,features].toarray())
    cells['PC1']=scores[:,0];cells['PC2']=scores[:,1]
    cells[['cell_id','donor','cell_type','disease','assay','PC1','PC2']].to_csv(out/'pca_scores.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,col in zip(axes,['cell_type','disease','assay']):
        for value,sub in cells.groupby(col):ax.scatter(sub.PC1,sub.PC2,s=2,alpha=.35,label=value,rasterized=True)
        ax.set(xlabel=f'PC1 ({model.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({model.explained_variance_ratio_[1]:.1%})',title=col.replace('_',' '))
        ax.legend(fontsize=6,markerscale=3)
    fig.suptitle('Independent atlas PCA; analysis subset capped at 100 cells per donor/type',fontsize=11)
    fig.tight_layout()
    for fmt in ['png','svg']:fig.savefig(out/f'pca.{fmt}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    donor=allcells.groupby('donor').agg(disease=('disease','first'),cells=('cell_id','size'),assay=('assay',lambda a:';'.join(sorted(a.unique()))))
    donor.to_csv(out/'donor_metadata.csv')
    donor.groupby('disease').agg(donors=('cells','size'),captured_cells=('cells','sum')).to_csv(out/'cohort_summary.csv')
    counts=pd.crosstab(allcells.donor,allcells.original_cell_type)
    proportions=counts.div(counts.sum(axis=1),axis=0)
    proportions.to_csv(out/'captured_cell_type_fractions.csv')
    fig,ax=plt.subplots(figsize=(9,7))
    image=ax.imshow(proportions.to_numpy(),aspect='auto',cmap='viridis',vmin=0,vmax=.8)
    ax.set_yticks(range(len(proportions)));ax.set_yticklabels([f'{i+1}: {donor.loc[d,"disease"]}' for i,d in enumerate(proportions.index)],fontsize=5)
    ax.set_xticks(range(len(proportions.columns)));ax.set_xticklabels(proportions.columns,rotation=50,ha='right',fontsize=7)
    ax.set_title('Observed captured-cell fractions; these are not tissue abundance estimates',fontsize=11)
    fig.colorbar(image,ax=ax,label='Fraction of captured cells');fig.tight_layout()
    for fmt in ['png','svg']:fig.savefig(out/f'donor_composition.{fmt}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    (out/'pca_config.json').write_text(json.dumps({'normalization':'log1p(counts per 10,000)','features':2000,'components':2,
        'explained_variance_ratio':model.explained_variance_ratio_.tolist(),'cells':len(cells),'donors':cells.donor.nunique(),
        'caution':'PCA uses capped counts, not the full atlas. It is exploratory and not used in model feature selection.'},indent=2))


if __name__=='__main__':main()
