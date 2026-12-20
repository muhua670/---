"""Fit independent expanding-window forests. Jobs parallelize by day, never inside a forest."""
from pathlib import Path
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import argparse, sys, platform, time, json, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, scipy, sklearn, joblib, threadpoolctl
from sklearn.ensemble import RandomForestRegressor
from prepare import CFG as C, BASE, DATA, design, require

def initialize():
    global X,Y,START
    t=design()
    X=np.ascontiguousarray(t[['RV_1d','RV_5d','RV_22d']].to_numpy())
    Y=t.actual_RV.to_numpy()
    START=int(t.split.eq('train').sum())

def forest(m,leaf,seed,trees):
    return RandomForestRegressor(n_estimators=int(trees),max_features=int(m),
            min_samples_leaf=int(leaf),max_depth=C['max_depth'],criterion=C['criterion'],
            min_samples_split=C['min_samples_split'],bootstrap=C['bootstrap'],
            max_samples=C['max_samples'],random_state=int(seed),n_jobs=1)

def task(job):
    seed,m,leaf,start,stop,trees,filename=job
    output=Path(filename)
    if output.is_file():
        arr=np.load(output,allow_pickle=False)
        if arr.shape==(stop-start,trees) and np.isfinite(arr).all(): return 'resumed'
    a=np.empty((stop-start,trees))
    for i in range(start,stop):
        j=START+i
        # The latest included training target is known on the current origin day.
        require(Y[j-1]==X[j,0],'Misaligned training cutoff')
        rf=forest(m,leaf,seed,trees).fit(X[:j],Y[:j])
        live=X[j:j+1].astype(np.float32)
        # Store each tree so the 128- and 192-tree experiments use identical prefixes.
        a[i-start]=[b.predict(live,check_input=False)[0] for b in rf.estimators_]
        if i==0:
            np.testing.assert_allclose(a[0].mean(),rf.predict(live)[0],atol=2e-12,rtol=0)
            if (seed,m,leaf)==(42,2,20):
                ref=pd.read_csv(DATA/'reference_first128.csv')
                np.testing.assert_allclose(a[0,:128],ref.tree_prediction,rtol=0,atol=1e-10)
    require((a>0).all() and np.isfinite(a).all(),'Invalid prediction')
    tmp=output.with_suffix('.tmp')
    with tmp.open('wb') as f: np.save(f,a,allow_pickle=False)
    tmp.replace(output)
    return 'fitted'

def run(out,workers):
    out.mkdir(parents=True,exist_ok=True)
    t=design()
    t.to_csv(out/'design.csv',index=False,float_format='%.17g')
    d=hashlib.sha256()
    for src in [DATA/'pretest.csv',BASE/'config/grid.json',BASE/'src/prepare.py',BASE/'src/fit.py']:
        d.update(src.read_bytes())
    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                  sklearn=sklearn.__version__,scipy=scipy.__version__,joblib=joblib.__version__,threadpoolctl=threadpoolctl.__version__)
    d.update(json.dumps(versions,sort_keys=True).encode())
    cp=out/'checkpoints'/d.hexdigest()[:16]
    cp.mkdir(parents=True,exist_ok=True)
    (out/'environment.json').write_text(json.dumps(dict(**versions,input_and_code_hash=d.hexdigest(),workers=workers),indent=2)+'\n')
    n=int(t.split.ne('train').sum())
    trees=C['check_estimators']
    jobs=[]
    specs=[]
    for seed in [C['seed'],C['check_seed']]:
        for m in C['main_max_features']+[C['bagging_max_features']]:
            for leaf in C['leaf_sizes']:
                key=f's{seed}_m{m}_l{leaf}'
                blocks=[]
                for i in range(0,n,10):
                    file=cp/f'{key}_{i:03d}.npy'
                    blocks.append(file)
                    jobs.append((seed,m,leaf,i,min(n,i+10),trees,str(file)))
                specs.append((key,blocks))
    ts=time.monotonic()
    print(f'{workers} workers | {len(jobs)} blocks | {len(specs)*n} forests x {trees} trees',flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for k,res in enumerate(pool.map(task,jobs),start=1):
            if k%10==0 or k==1:
                print(k,jobs[k-1][-1].split('/')[-1],res,round(time.monotonic()-ts,2),flush=True)
    a={key:np.concatenate([np.load(p,allow_pickle=False) for p in files]) for key,files in specs}
    np.savez_compressed(out/'trees.npz',**a)
    print('Finished',round(time.monotonic()-ts,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'rerun')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    run(args.out.resolve(),args.workers)
