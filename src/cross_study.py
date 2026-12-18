"""Combined study/protocol transfer: Baron inDrop references -> IIDP 10x targets."""
import json
import numpy as np
import pandas as pd
from full_suite import ROOT,dataset,seed_for,reference,tune,TYPES,aggregate_by_donor


def main():
    b,bm,bg=dataset('baron');x,xm,xg=dataset('islet48')
    common,bi,xi=np.intersect1d(bg,xg,return_indices=True)
    b=b[:,bi];x=x[:,xi]
    reference_ids=np.flatnonzero(bm.cell_type.isin(TYPES))
    agg,am=aggregate_by_donor(b[reference_ids],bm.iloc[reference_ids].reset_index(drop=True))
    a_ids=np.arange(len(am))
    phi,features=reference(agg,am,a_ids,500)
    kap,scores=tune(agg,am,a_ids,500)
    donors=json.loads((ROOT/'results/full/islet48_main/config.json').read_text())['eligible_donors']
    folder=ROOT/'results/full/cross_study';(folder/'cases').mkdir(parents=True,exist_ok=True)
    rows=[]
    for donor in donors:
        rng=np.random.default_rng(seed_for(('cross-study',donor)))
        for mix in range(4):
            numbers=rng.multinomial(100,rng.dirichlet(np.ones(5)));parts=[]
            for t,n in zip(TYPES,numbers):
                ids=np.flatnonzero(xm.donor.eq(donor)&xm.cell_type.eq(t))
                chosen=rng.choice(ids,n,replace=True)
                parts.append(np.asarray(x[chosen][:,features].sum(axis=0)).ravel())
            parts=np.asarray(parts,float);truth=parts.sum(axis=1)/parts.sum()
            for depth in [2000,20000]:
                metadata=dict(dataset='Baron_to_islet48',donor=donor,seed=4762,mixture=mix,depth=depth,scenario='cross_study',genes=500,kappa=kap)
                metadata['case_id']=str(seed_for(json.dumps(metadata,sort_keys=True)))
                np.savez_compressed(folder/'cases'/f"{metadata['case_id']}.npz",y=rng.multinomial(depth,parts.sum(axis=0)/parts.sum()),
                                    phi=phi,truth=truth,parts=parts,gene_names=common[features],metadata=json.dumps(metadata))
                rows.append(metadata)
    pd.DataFrame(rows).to_csv(folder/'cases.csv',index=False)
    scores.to_csv(folder/'kappa_tuning.csv',index=False)
    (folder/'config.json').write_text(json.dumps({'common_genes':len(common),'reference_study':'Baron GSE84133, inDrop, all four human donors',
        'target_study':'Bandesh et al., GSE221156, 10x v2/v3, selected 24 donors','genes_selected_on':'Baron references only','kappa':kap,
        'caution':'Study, donor population and assay differ jointly; this is not an isolated causal protocol comparison. Gene-panel RNA truth recomputed from target counts.'},indent=2))
    print('Prepared',len(rows),'cross-study cases;',len(common),'common symbols')


if __name__=='__main__':main()
