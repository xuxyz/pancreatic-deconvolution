"""Extract authentic integer raw counts from the versioned CELLxGENE H5AD.

Uses streaming CSR blocks; never densifies the 245,878 x 26,936 atlas.
The full annotation census is retained. Analysis counts cap each donor/type
at 100 cells, chosen with a fixed seed before model fitting.
"""
from pathlib import Path
import hashlib
import json
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]


def column(group,name):
    obj=group[name]
    if isinstance(obj,h5py.Group):
        categories=obj['categories'].asstr()[:] if obj['categories'].dtype.kind in ['O','S','U'] else obj['categories'][:]
        codes=obj['codes'][:]
        if np.any(codes<0):
            return np.array([categories[c] if c>=0 else '' for c in codes])
        return categories[codes]
    return obj.asstr()[:] if obj.dtype.kind in ['O','S','U'] else obj[:]


def main():
    folder=ROOT/'data/external/islet48_processed';folder.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/external/islet48.h5ad'
    mapping={'pancreatic A cell':'alpha','type B pancreatic cell':'beta','pancreatic D cell':'delta',
             'pancreatic PP cell':'gamma','pancreatic ductal cell':'ductal'}
    with h5py.File(source) as f:
        obs=f['obs']
        meta=pd.DataFrame({key:column(obs,key) for key in ['donor_id','cell_type','disease','assay']})
        meta['cell_id']=column(obs,'_index')
        meta=meta.rename(columns={'donor_id':'donor','cell_type':'original_cell_type'})
        meta['cell_type']=meta.original_cell_type.map(mapping).fillna('excluded')
        meta.to_csv(folder/'full_cell_metadata.csv',index=False)
        pd.crosstab(meta.donor,meta.original_cell_type).to_csv(folder/'full_donor_type_counts.csv')
        rng=np.random.default_rng(481126)
        chosen=[]
        for (donor,t),ids in meta[meta.cell_type.ne('excluded')].groupby(['donor','cell_type']).groups.items():
            chosen.extend(rng.choice(np.asarray(list(ids)),size=min(100,len(ids)),replace=False))
        chosen=np.array(sorted(chosen))
        raw=f['raw/X'];pointer=raw['indptr'][:]
        matrices=[]
        for start in range(0,len(meta),1024):
            stop=min(start+1024,len(meta));selected=chosen[(chosen>=start)&(chosen<stop)]
            if not len(selected):continue
            lo,hi=pointer[start],pointer[stop]
            values=raw['data'][lo:hi]
            if not (np.isfinite(values).all() and (values>=0).all() and np.allclose(values,np.rint(values),atol=1e-8,rtol=0)):
                raise ValueError('raw.X is not nonnegative integer count data')
            block=sparse.csr_matrix((values.astype(np.int32),raw['indices'][lo:hi],pointer[start:stop+1]-lo),shape=(stop-start,raw.attrs['shape'][1]))
            matrices.append(block[selected-start])
        matrix=sparse.vstack(matrices).tocsr()
        genes=column(f['raw/var'],'feature_name')
        # Collapse duplicate symbols by summing their authentic count columns.
        unique,inverse=np.unique(genes,return_inverse=True)
        if len(unique)!=len(genes):
            projection=sparse.csr_matrix((np.ones(len(genes),np.int32),(np.arange(len(genes)),inverse)),shape=(len(genes),len(unique)))
            matrix=(matrix@projection).tocsr();genes=unique
        sparse.save_npz(folder/'counts.npz',matrix)
        meta.iloc[chosen].to_csv(folder/'cells.csv',index=False)
        np.save(folder/'genes.npy',np.array(genes,dtype=str))
        info={'dataset_version_id':'464a2c70-ebab-48c2-818d-be44c0a9c29e','url':'https://datasets.cellxgene.cziscience.com/464a2c70-ebab-48c2-818d-be44c0a9c29e.h5ad',
              'doi':'10.1038/s44318-026-00744-w','original_cells':len(meta),'original_donors':meta.donor.nunique(),
              'raw_assay':'raw.X','analysis_cells':len(chosen),'analysis_genes':len(genes),'cap_per_donor_type':100,'selection_seed':481126,
              'cell_type_mapping':mapping,'source_bytes':source.stat().st_size,'integer_validation':'Every streamed raw-count value in blocks containing selected cells checked before integer conversion.'}
    h=hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda:stream.read(2**24),b''):h.update(block)
    info['source_sha256']=h.hexdigest()
    (folder/'provenance.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2),flush=True)


if __name__=='__main__':main()
