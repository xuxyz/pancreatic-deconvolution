import json
import concurrent.futures
import shutil
import argparse
import numpy as np
from full_suite import ROOT,seed_for,posterior_rows
from reference_uncertainty import gibbs


def one(task):
    folder,path,record,diag,warmup,draws=task
    metadata={k:diag[k] for k in ['dataset','donor','seed','mixture','depth','scenario','genes','kappa','case_id']}
    if 'simulator_arm' in diag:metadata['simulator_arm']=diag['simulator_arm']
    d=np.load(folder/'cases'/f"{diag['case_id']}.npz")
    seed_key=('refinement',diag['case_id']) if draws==50000 else ('refinement',diag['case_id'],draws)
    chains,info=gibbs(d['y'],d['phi'],diag['kappa'],np.random.default_rng(seed_for(seed_key)),warmup=warmup,draws=draws)
    info['diagnostic_pass']=bool(info['max_rhat']<=1.02 and info['min_chain_ess']>=100)
    info['refined']=True
    original=folder/'first_screen_checkpoints';original.mkdir(exist_ok=True)
    if not (original/path.name).exists():shutil.copy2(path,original/path.name)
    record['predictions']=[r for r in record['predictions'] if r['method']!='uncertain_Gibbs']
    record['predictions'].extend(posterior_rows(chains.reshape(-1,5),d['truth'],metadata,'uncertain_Gibbs',{'diagnostic_pass':info['diagnostic_pass']}))
    record['diagnostics']=[r for r in record['diagnostics'] if r['method']!='uncertain_Gibbs']
    record['diagnostics'].append(dict(metadata,method='uncertain_Gibbs',**info))
    temp=path.with_suffix('.refining');temp.write_text(json.dumps(record));temp.replace(path)
    if metadata['mixture']==0:
        np.savez_compressed(folder/'checkpoints'/f"{metadata['case_id']}_refined_chains.npz",chains=chains[:,::5])
    return dict(case=metadata['case_id'],**info)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--draws',type=int,default=50000);parser.add_argument('--warmup',type=int,default=10000)
    args=parser.parse_args()
    tasks=[]
    for name in ['baron_main','islet48_main','simbu']:
        folder=ROOT/'results/full'/name
        for path in sorted((folder/'checkpoints').glob('*_main.json')):
            record=json.loads(path.read_text())
            for d in record['diagnostics']:
                if d['method']=='uncertain_Gibbs' and not d['diagnostic_pass'] and d.get('draws_per_chain',0)<args.draws:
                    if d['scenario']=='held_out_donor' or name=='simbu':tasks.append((folder,path,record,d,args.warmup,args.draws))
    print('Refining',len(tasks),'identified failures',flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(one,tasks)):
            print(i+1,'/',len(tasks),result,flush=True)
