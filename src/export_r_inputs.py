"""Export matched GEP inputs for BayesPrism and donor-restricted inputs for SimBu."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import io
from run_interim import ROOT,load_counts,TYPES


def main():
    base=ROOT/'results/full';out=base/'r_comparisons';out.mkdir(exist_ok=True)
    cases=pd.read_csv(base/'baron_main/cases.csv')
    chosen=cases[(cases.seed==4762)&(cases.mixture<3)&cases.scenario.isin(['held_out_donor','gene_bias'])]
    groups=[]
    for (donor,scenario),rows in chosen.groupby(['donor','scenario']):
        folder=out/f'{donor}_{scenario}';folder.mkdir(exist_ok=True)
        loaded=[np.load(base/'baron_main/cases'/f'{cid}.npz') for cid in rows.case_id]
        genes=loaded[0]['gene_names'];phi=loaded[0]['phi']
        pd.DataFrame(phi.T,index=TYPES,columns=genes).to_csv(folder/'reference.csv')
        pd.DataFrame([d['y'] for d in loaded],index=rows.case_id,columns=genes).to_csv(folder/'mixtures.csv')
        rows.to_csv(folder/'cases.csv',index=False)
        groups.append({'group':folder.name,'directory':folder.name})
    pd.DataFrame(groups).to_csv(out/'groups.csv',index=False)
    counts,meta,genes=load_counts()
    sim=base/'simbu';sim.mkdir(exist_ok=True)
    for donor in sorted(meta.donor.unique()):
        rows=chosen[chosen.donor.eq(donor)&chosen.scenario.eq('held_out_donor')]
        first=np.load(base/'baron_main/cases'/f'{rows.case_id.iloc[0]}.npz')
        selected=first['gene_names'];idx=np.array([np.flatnonzero(genes==g)[0] for g in selected])
        ids=np.flatnonzero(meta.donor.eq(donor)&meta.cell_type.isin(TYPES))
        x=counts[ids][:,idx].T.tocsr()
        # Type-specific RNA mass tags retain exact component contributions before
        # depth resampling. Custom fixed scaling is unaffected by these tags.
        tags=np.stack([np.asarray(x.sum(axis=0)).ravel()*(meta.iloc[ids].cell_type.to_numpy()==t) for t in TYPES])
        from scipy import sparse
        allx=sparse.vstack([x,sparse.csr_matrix(tags)])
        io.mmwrite(sim/f'{donor}_counts.mtx',allx)
        pd.Series(list(selected)+['MASS_TAG_'+t for t in TYPES]).to_csv(sim/f'{donor}_genes.txt',index=False,header=False)
        pd.DataFrame({'ID':meta.iloc[ids].cell_id.to_numpy(),'cell_type':meta.iloc[ids].cell_type.to_numpy()}).to_csv(sim/f'{donor}_cells.csv',index=False)
        pd.DataFrame(first['phi'],index=selected,columns=TYPES).to_csv(sim/f'{donor}_reference.csv')
    print('Exported',len(chosen),'BayesPrism observations and four SimBu inputs')


if __name__=='__main__':main()
