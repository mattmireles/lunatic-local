"""Compare independent GPU kernels on pinned PTQ matrices. Invoke inside GPU lock."""
import os, pathlib, hashlib, subprocess, json, collections, statistics
import numpy as np
from meta import read

data=pathlib.Path('data')
out=pathlib.Path('evidence')
weights=data/'b.gguf'
a,t=read(weights)
keys=a['prism.hadamard.weight_names']
assert len(keys)==401 and all(t[key][0]==143 for key in keys)
shapes=collections.Counter(tuple(t[key][1]) for key in keys)
slices={}
start=0
for k in a['prism.hadamard.sign_widths']:
    slices[k]=np.array(a['prism.hadamard.sign_values'][start:start+k],np.float32)
    start+=k
assert start==28672
rows=open(out/'kernels.jsonl','w')
def emit(**kwargs):
    print(json.dumps(kwargs),file=rows,flush=True)
    print(kwargs.get('name'),kwargs['kernel'],kwargs.get('m'),kwargs.get('relative_l2'),kwargs.get('us_median'),flush=True)
def rel(y,ref):
    return float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
def run(*cmd):
    raw=subprocess.check_output([str(s) for s in cmd],text=True)
    return list(map(json.loads,raw.splitlines()))
def fwht(x):
    x=x.copy()
    for b in range(10):
        z=x.reshape(-1,2,1<<b)
        first=z[:,0,:].copy()
        z[:,0,:]+=z[:,1,:]
        z[:,1,:]=first-z[:,1,:]
    return x/32
def fixture(k,m,perm):
    fn={5120:'xn',6144:'gdn',17408:'gatef'}[k]
    path=out/'q/32000'/f'{fn}.f32'
    x=np.fromfile(path,np.float32).reshape(128,k)[:m]
    assert np.isfinite(x).all() and x.any()
    if perm:x=x.reshape(m,3,16,128).transpose(0,2,1,3).reshape(m,k)
    signs=slices[k]
    ref=fwht(x*signs)
    if m==128:ref=ref.astype(np.float16).astype(np.float32)
    return path,ref
def CPU(off,n,k,x):
    # Decode only the evenly spaced output rows used in the numerical check.
    idx=np.linspace(0,n-1,128,dtype=int)
    blk=np.memmap(weights,mode='r',offset=off,dtype='u1',shape=(n,k//128,28))[idx]
    p=[]
    for beg,end,sz in [(0,16,5),(16,24,5),(24,26,4)]:
        for power in range(sz):
            byte=(blk[:,:,beg:end].astype(np.int32)*3**power)%256
            p.append(byte*3//256-1)
    d=blk[:,:,26:].copy().view('<f2').astype(np.float32)
    w=np.concatenate(p,axis=2)*d
    return idx,x.astype(np.float64)@w.reshape(128,k).T
def custom(name,path,off,n,k,m,x,perm=0):
    y=data/'output.f32'
    ts=run('./custom',name,path,off,n,k,m,x,y,perm)
    med=statistics.median(r['gpu_us'] for r in ts if r['rep']>=0)
    return ts,med,np.fromfile(y,np.float32).reshape(m,n)
for m in [1,128]:
    for k,perm,count in [(5120,0,128+int(m==1)),(6144,1,48),(6144,0,16),(17408,0,64)]:
        path,ref=fixture(k,m,perm)
        s=data/'signs.f32';slices[k].tofile(s)
        ts,med,y=custom('fw',s,0,k,k,m,path,perm)
        err=rel(y,ref)
        emit(name=f'{k}-{perm}',kernel='fw',m=m,k=k,count=count,relative_l2=err,us_median=med,raw=ts)
        assert err<=0.002
    for (k,n),count in sorted(shapes.items()):
        if n==248320 and m>1:continue
        name=next(w for w in keys if t[w][1]==[k,n])
        off=t[name][2]
        _,x=fixture(k,m,int('ssm_out' in name))
        inp=data/'act.f32';x.tofile(inp)
        idx,ref=CPU(off,n,k,x)
        meta=dict(name=name,n=n,k=k,m=m,count=count,input_sha=hashlib.sha256(x.tobytes()).hexdigest())
        for which in ['prism']+(['mv1','mv2','mv3','mv4'] if m==1 else ['pf','pf64']):
            if which=='prism':
                op=data/'prism.f32'
                ts=run('./prism/project',weights,off,n,k,m,inp,op)
                med=ts[0]['median_us']
                y=np.fromfile(op,np.float32).reshape(m,n)
            else:
                ts,med,y=custom(which,weights,off,n,k,m,inp)
            err=rel(y[:,idx],ref)
            emit(**meta,kernel=which,relative_l2=err,max_abs=float(np.max(np.abs(y[:,idx]-ref))),us_median=med,raw=ts)
