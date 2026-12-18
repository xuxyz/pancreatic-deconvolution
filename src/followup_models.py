import ctypes as ct
from pathlib import Path
import subprocess
import sysconfig
import numpy as np
from models import rhat_ess

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'.cache/followup_sampler.so'
kernel=None

def build():
    LIB.parent.mkdir(exist_ok=True)
    numpy=Path(np.__file__).parent
    subprocess.run(['cc','-std=c99','-O3','-shared','-fPIC','-I'+np.get_include(),
                    '-I'+sysconfig.get_paths()['include'],str(ROOT/'src/followup_sampler.c'),
                    str(numpy/'random/lib/libnpyrandom.a'),str(numpy/'core/lib/libnpymath.a'),
                    '-o',str(LIB)],check=True)

def fast_gibbs(y,phi,kappa,seed,burn,n):
    global kernel
    if kernel is None:
        kernel=ct.CDLL(str(LIB)).sample_allocations
        kernel.restype=None
        kernel.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,
                         ct.c_int,ct.c_int,ct.c_void_p]
    assert phi.shape==(len(y),5) and (phi>0).all() and np.allclose(phi.sum(0),1)
    assert kappa>0 and 0<y.sum()<2**30 and (y>=0).all() and (y==np.floor(y)).all()
    mask=y>0
    counts=np.ascontiguousarray(y[mask],np.int64)
    a=np.ascontiguousarray(kappa*phi[mask],float)
    rest=np.ascontiguousarray(kappa*phi[~mask].sum(0),float)
    samples=np.empty((4,n,5))
    for s,chain in zip(np.random.SeedSequence(seed).spawn(4),samples):
        rng=np.random.default_rng(s)
        kernel(rng.bit_generator.ctypes.bit_generator,len(counts),counts.ctypes.data,
               a.ctypes.data,rest.ctypes.data,burn,n,chain.ctypes.data)
    if not np.isfinite(samples).all():raise ArithmeticError('allocation failed')
    r,e=rhat_ess(samples)
    return samples.reshape(-1,5),dict(rhat=float(max(r)),ess=float(min(e)),passed=bool(max(r)<=1.02 and min(e)>=100),draws=n,warmup=burn)

if __name__=='__main__':
    build()
