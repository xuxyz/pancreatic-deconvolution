"""Convert external SimBu aggregates into observed counts with exact RNA targets."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from full_suite import ROOT,seed_for,TYPES


def main():
    folder=ROOT/'results/full/simbu';(folder/'cases').mkdir(exist_ok=True)
    manifest=[]
    for path in sorted(folder.glob('*_bulk.csv')):
        donor=path.name.split('_')[0];arm=path.name[len(donor)+1:-len('_bulk.csv')]
        bulk=pd.read_csv(path,index_col=0)
        truth=pd.read_csv(folder/f'{donor}_{arm}_rna_truth.csv',index_col=0).loc[['MASS_TAG_'+t for t in TYPES]]
        phi=pd.read_csv(folder/f'{donor}_reference.csv',index_col=0)
        bulk=bulk.reindex(phi.index,fill_value=0)
        for mix in range(bulk.shape[1]):
            rng=np.random.default_rng(seed_for(('SimBu',donor,arm,mix)))
            prob=bulk.iloc[:,mix].to_numpy();prob=prob/prob.sum()
            for depth in [2000,20000]:
                case=dict(dataset='baron_SimBu',donor=donor,seed=4762,mixture=mix,depth=depth,
                          scenario='simbu_'+arm,simulator_arm=arm,genes=len(phi),kappa=1000.)
                case['case_id']=str(seed_for(json.dumps(case,sort_keys=True)))
                np.savez_compressed(folder/'cases'/f"{case['case_id']}.npz",y=rng.multinomial(depth,prob),
                                    phi=phi.to_numpy(),truth=truth.iloc[:,mix].to_numpy(),metadata=json.dumps(case))
                manifest.append(case)
    pd.DataFrame(manifest).to_csv(folder/'cases.csv',index=False)
    (folder/'config.json').write_text(json.dumps({'package':'SimBu 1.12.0','samples_per_donor_arm':8,'donors':4,'ncells':100,
        'RNA_truth':'Type-specific count-mass bookkeeping rows, aggregated and scaled identically to expression, removed before depth resampling. Sum of tags verified equal to real gene sum.',
        'scope':'Custom fixed RNA-content scaling only; not a complete simulation of bulk protocol effects.'},indent=2))
    print('Imported',len(manifest),'SimBu cases')


if __name__=='__main__':main()
