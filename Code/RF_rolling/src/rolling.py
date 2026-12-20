"""Frozen-parameter one-step rolling forecasts. Each fit receives prior history only."""
from pathlib import Path
import os, argparse, json, hashlib, platform, time
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
import pandas as pd
import sklearn, scipy
from sklearn.ensemble import RandomForestRegressor
from concurrent.futures import ProcessPoolExecutor

BASE=Path(__file__).resolve().parents[1]
C=json.loads((BASE/'config/har.json').read_text())
LOCK=json.loads((BASE/'config/selected_rf.json').read_text())
P=LOCK['params']
RULES=['raw','TR1','TR2','TR3']
HAR=['HAR','HAR-TR1','HAR-TR2','HAR-TR3']
RF=['RF','RF-TR1','RF-TR2','RF-TR3']
MODELS=HAR+RF
def require(ok,msg):
    if not ok: raise ValueError(msg)

def source():
    f=BASE/'data'/C['file']
    require(hashlib.sha256(f.read_bytes()).hexdigest()==C['sha256'],'CSV fingerprint mismatch')
    a=pd.read_csv(f)
    a['date']=a.Var1.str[:10]
    a=a.loc[(a.Symbol==C['symbol'])&a.date.between(C['start'],C['end'])].sort_values('date').reset_index(drop=True)
    t=a.date.to_numpy()
    y=(a[C['field']]*C['scale']).to_numpy()
    require(len(t)==3643 and a.date.is_unique and np.isfinite(y).all() and (y>0).all(),'Invalid data')
    require(t[2742]==LOCK['validation_end']=='2016-04-20' and t[2743]=='2016-04-21' and t[-1]=='2019-12-31','Date boundary')
    require(C['window_raw']==2743 and C['n_test']==900 and C['horizon']==1,'Unexpected window')
    require(P==dict(n_estimators=128,criterion='squared_error',max_features=2,min_samples_leaf=10,
                    bootstrap=True,max_depth=None,random_state=42,min_samples_split=2,max_samples=None,n_jobs=1),'Settings changed')
    return t,y

def window(history):
    require(history.shape==(2743,),'Window length')
    cells=np.lib.stride_tricks.sliding_window_view(history,22)
    x=np.column_stack([cells[:,-1],cells[:,-5:].mean(1),cells.mean(1)])
    require(x.shape==(2722,3),'Feature shape')
    q25,q75,q95=np.quantile(x,[.25,.75,C['q_upper']],axis=0,method=C['quantile_method'])
    caps=np.array([[np.inf]*3,q95,x.mean(0)+C['sd_multiple']*x.std(0,ddof=C['std_ddof']),
                   q75+C['iqr_multiple']*(q75-q25)])
    return x,caps

def fit_window(history):
    # This function has no date t+1 observation.
    X,caps=window(history)
    audit=[]; trees=[]
    for i,cap in enumerate(caps):
        z=np.minimum(X,cap)
        x=np.ascontiguousarray(z[:-1])
        label=z[1:,0].copy()
        live=z[-1:].copy()
        require(len(x)==len(label)==2721 and label[-1]==live[0,0],'Training pairs')
        ols=np.linalg.lstsq(np.c_[np.ones(len(x)),x],label,rcond=None)[0]
        h=float(np.r_[1.,live[0]]@ols)
        model=RandomForestRegressor(**P).fit(x,label)
        rf=float(model.predict(live)[0])
        sample=live.astype('float32')
        tree=np.array([tr.predict(sample,check_input=False)[0] for tr in model.estimators_])
        require(abs(tree.mean()-rf)<1e-11 and rf>0 and h>0,'Check tree mean / positivity')
        trees.append(tree)
        audit.append([h,rf,*np.where(np.isfinite(cap),cap,np.nan),*X[-1],*live[0],label[-1],
                      *(X[:-1]>cap).sum(0),int((X[1:,0]>cap[0]).sum()),tree.std(ddof=0)])
    return np.array(audit),np.array(trees)

def job(arg):
    offset,history,fn=arg
    path=Path(fn)
    if path.exists():
        with np.load(path,allow_pickle=False) as a:
            if a['audit'].shape==(5,4,17) and a['trees'].shape==(5,4,128):
                return offset,'resumed'
    res=[fit_window(history[k:k+2743]) for k in range(5)]
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f,audit=np.stack([p[0] for p in res]),trees=np.stack([p[1] for p in res]))
    tmp.replace(path)
    return offset,'fit'

def save(df,name,out):
    df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.16g')

def run(out,workers):
    dates,y=source()
    out.mkdir(exist_ok=True,parents=True)
    env=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__)
    tag=hashlib.sha256(Path(__file__).read_bytes()+json.dumps([C,P,env],sort_keys=True).encode()).hexdigest()[:16]
    cache=out/'checkpoints'/tag
    cache.mkdir(exist_ok=True,parents=True)
    tasks=[(i,y[i:i+2747],str(cache/f'block_{i:03d}.npz')) for i in range(0,900,5)]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,(i,status) in enumerate(pool.map(job,tasks),1):
            if j%10==0 or j==1:print(f'{j*5}/900 {dates[2743+i+4]} {status} {time.monotonic()-start:.1f}s',flush=True)
    audits=[];alltrees=[]
    for _,_,file in tasks:
        with np.load(file,allow_pickle=False) as z:
            audits.append(z['audit']);alltrees.append(z['trees'])
    audit=np.concatenate(audits);trees=np.concatenate(alltrees)
    require(trees.shape==(900,4,128),'Incomplete')
    meta=pd.DataFrame(dict(target_date=dates[2743:],origin_date=dates[2742:-1],history_start=dates[:900],
        first_feature=dates[21:921],first_label=dates[22:922],last_train_feature=dates[2741:-2],
        last_label_date=dates[2742:-1],n_train=2721,actual=y[2743:]))
    pred=meta[['origin_date','target_date','actual']].copy()
    for i,n in enumerate(HAR):pred[n]=audit[:,i,0]
    for i,n in enumerate(RF):pred[n]=audit[:,i,1]
    ref=pd.read_csv(BASE/'data/har_reference.csv')
    np.testing.assert_array_equal(pred.iloc[:,:2],ref.iloc[:,:2])
    delta=np.abs(pred.iloc[:,2:7].values-ref.iloc[:,2:7].values)
    require(delta.max()<1e-10,'Original HAR predictions not reproduced')
    np.testing.assert_allclose(trees.mean(2),pred[RF],rtol=0,atol=1e-11)
    cols=['HAR_prediction','RF_prediction','cap_D','cap_W','cap_M','raw_D','raw_W','raw_M',
          'live_D','live_W','live_M','last_train_label','capped_D','capped_W','capped_M','capped_labels','tree_sd']
    a=pd.DataFrame(audit.reshape(-1,len(cols)),columns=cols)
    a.insert(0,'rule',np.tile(RULES,900))
    for k in cols[12:16]:a[k]=a[k].astype(int)
    detail=pd.concat([meta.loc[meta.index.repeat(4)].reset_index(drop=True),a],axis=1)
    save(pred,'predictions',out);save(detail,'windows',out);save(detail.iloc[:4],'first_window',out)
    np.savez_compressed(out/'trees.npz',**dict(zip(RF,trees.transpose(1,0,2))))
    env.update(n_days=900,rf_fits=3600,n_tree_forecasts=trees.size,workers=workers,
        max_abs_diff_reference_HAR=float(delta[:,1:].max()),config=P)
    (out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    print(env);print(pred.iloc[[0,-1]].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'rerun')
    p.add_argument('--workers',type=int,default=4)
    opt=p.parse_args()
    run(opt.out.resolve(),opt.workers)
