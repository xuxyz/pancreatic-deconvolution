from run_followup import OUT,BASE,metrics
from full_suite import seed_for
from followup_models import fast_gibbs
import json
import shutil
import numpy as np
from concurrent.futures import ProcessPoolExecutor

def one(path):
    record=json.loads(path.read_text())
    if record['passed'] or record['draws']>=100000:return
    archive=OUT/'outer_first_screen'/path.name
    if not archive.exists():shutil.copy2(path,archive)
    with np.load(BASE/'cases'/f"{record['case_id']}.npz") as d:
        draws,diag=fast_gibbs(d['y'],d['phi'],record['kappa'],
                             seed_for(('outer_refine',record['case_id'])),20000,100000)
        record.update(diag)
        record['predictions']=metrics(draws,d['truth'])
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record));tmp.replace(path)
    print(record['case_id'],diag,flush=True)

if __name__=='__main__':
    (OUT/'outer_first_screen').mkdir(exist_ok=True)
    files=[p for p in (OUT/'outer_fits').glob('*.json') if not json.loads(p.read_text())['passed']]
    print('Refining',len(files),'outer fits',flush=True)
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(one,files))
