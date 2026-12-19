"""SSEC, Wen et al. (2022), DOI 10.1002/for.2807. One trading day ahead.
Run with Python 3.12 and NumPy/pandas. Paper constants enter comparisons ONLY.
All paths are relative to the project. Input snapshots are never overwritten.
"""
from pathlib import Path
from math import sqrt, erfc
import hashlib, json, platform, argparse
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

BASE = Path(__file__).resolve().parents[1]
CONFIG = BASE / 'config'
CFG = json.loads((CONFIG/'settings.json').read_text(encoding='utf8'))
NAMES = ['HAR', 'TR1', 'TR2', 'TR3']
PERIODS = ['D', 'W', 'M']
LOSSES = ['QLIKE', 'MSE', 'MAE']
def check(condition, label):
    if not condition:
        raise ValueError(label)

def data():
    path = BASE/'data'/'raw'/CFG['file']
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    check(digest == CFG['sha256'], "Different CSV. Check input version and config.")
    source = pd.read_csv(path, dtype={'Var1':str})
    # Preserve date labels before timezone conversion. Never use UTC as a date key.
    source['date'] = source.Var1.str[:10]
    f = source.loc[source.Symbol.eq(CFG['symbol']) &
                   source.date.between(CFG['start'], CFG['end'])].sort_values('date').copy()
    check(len(f)==3643 and f.date.is_unique, 'Date key or sample size')
    f['RV'] = f[CFG['field']] * CFG['scale']
    y = f.RV.to_numpy()
    check(np.all(np.isfinite(y) & (y>0)), 'Invalid RV')
    utc = pd.to_datetime(f.Var1,utc=True).dt.strftime('%Y-%m-%d')
    info = dict(raw_rows=len(source), raw_columns=source.shape[1]-1, sha256=digest,
                sample=len(f), sample_start=f.date.iloc[0], sample_end=f.date.iloc[-1],
                equal_rv5_ss=bool(f.rv5.eq(f.rv5_ss).all()),
                utc_changed=int((utc!=f.date).sum()),
                utc_changed_test=int((utc!=f.date).tail(CFG['n_test']).sum()),
                raw_mean=y.mean(), raw_sd=y.std(ddof=1))
    return f[['date','rv5','RV']],info

def features(y):
    """Row 0 ends on day 22, includes that day in all three periods."""
    a = sliding_window_view(y,22)
    return np.column_stack([a[:,-1], a[:,-5:].mean(axis=1), a.mean(axis=1)])

def caps(x):
    q1,q3,q95 = np.quantile(x,[.25,.75,CFG['q_upper']], axis=0,method=CFG['quantile_method'])
    return np.array([[np.inf]*3, q95, x.mean(0)+CFG['sd_multiple']*x.std(0,ddof=CFG['std_ddof']),
                     q3+CFG['iqr_multiple']*(q3-q1)])

def estimate(z):
    # The next row's *daily* value is the label. The last row has no future label.
    X = np.column_stack([np.ones(len(z)-1),z[:-1]])
    y = z[1:,0]
    beta,_,rank,_ = np.linalg.lstsq(X,y,rcond=None)
    check(rank==4,'Singular design')
    resid = y - X@beta
    r2 = 1 - (resid@resid)/np.sum((y-y.mean())**2)
    return np.r_[1.,z[-1]]@beta, beta, r2

def describe(v):
    n=len(v)
    u=(v-v.mean())/v.std(ddof=0)
    s=(u**3).mean()
    k=(u**4).mean()
    jb=n/6*(s*s+(k-3)**2/4)
    q5=n*(n+2)*sum((u[lag:]@u[:-lag]/n)**2/(n-lag) for lag in range(1,6))
    return dict(mean=v.mean(),min=v.min(),max=v.max(),sd=v.std(ddof=1),skew=s,kurt=k,JB=jb,Q5=q5)

def comparison(table,key,name,metric,val,ref):
    return dict(table=table, item=key,model=name,metric=metric,paper=ref,computed=val,
                delta=val-ref,match_3dp=bool(abs(val-ref)<.0005+1e-12))

def insample(y,ref,save):
    # Nothing from this function is passed into rolling forecasts.
    x=features(y)
    source=pd.read_csv(CONFIG/'paper_table1.csv').set_index(['period','model'])
    summary,regs,comp=[],[],[]
    r0=estimate(x)[2]
    for model,c in zip(NAMES,caps(x)):
        z=np.minimum(x,c)
        for j,p in enumerate(PERIODS):
            d=describe(z[:,j])
            summary.append(dict(period=p,model=model,n=len(z),cap=c[j] if model!='HAR' else None,**d))
            for col,val in d.items():
                comp.append(comparison(1,p,model,col,val,source.loc[(p,model),col]))
        _,b,r2=estimate(z)
        pp=100*(r2-r0)
        other=100*(estimate(features(np.minimum(y,c[0])))[2]-r0)
        regs.append(dict(model=model,n=len(z)-1,b0=b[0],bD=b[1],bW=b[2],bM=b[3],
                         R2=r2,gain_pp=pp,daily_first_gain_pp=other))
        if model!='HAR':
            comp.append(comparison(2,'h1',model,'gain_pp',pp,ref.loc[model,'gain_pp']))
    save('table1_stats',summary)
    save('table2_h1',regs)
    return comp

def forecast(history):
    """This function receives exactly 2743 observations and no test-day truth."""
    z=features(history)
    check(z.shape==(2722,3),'Unexpected window')
    for model,c in zip(NAMES,caps(z)):
        f=np.minimum(z,c)
        pred,b,_=estimate(f)
        check(np.isfinite(pred) and pred>0, 'Nonpositive forecast; QLIKE undefined')
        yield dict(model=model,forecast=pred,n_train=len(z)-1,
                   **{f'cap_{k}':v if np.isfinite(v) else None for k,v in zip(PERIODS,c)},
                   **dict(zip(['raw_D','raw_W','raw_M'],z[-1])),
                   **dict(zip(['live_D','live_W','live_M'],f[-1])),
                   **dict(zip(['b0','bD','bW','bM'],b)),last_label=f[-1,0])

def rolling(y,dates):
    w=CFG['window_raw']
    rows=[]
    for t in range(w,len(y)):
        forecasts=list(forecast(y[t-w:t])) # exclude t
        for item in forecasts:
            a=y[t]
            f=item['forecast']
            e=a-f
            r=a/f
            rows.append(dict(target_date=dates[t],origin_date=dates[t-1],actual=a,
                **item,error=e,SE=e*e,AE=abs(e),QLIKE=r-np.log(r)-1,QLIKE_eq8=np.log(f)+r,
                history_start=dates[t-w],first_X=dates[t-w+21],first_label=dates[t-w+22],
                last_X_train=dates[t-2],last_label_date=dates[t-1]))
    return pd.DataFrame(rows)

def evaluate(long,ref,save):
    bymodel=[long[long.model.eq(m)].reset_index(drop=True) for m in NAMES]
    base=bymodel[0]
    pred=base[['origin_date','target_date','actual']].copy()
    stats,dm,comp=[],[],[]
    for model,tab in zip(NAMES,bymodel):
        check(tab[['origin_date','target_date','actual']].equals(base[['origin_date','target_date','actual']]),'Date alignment')
        pred[model]=tab.forecast
        row=dict(model=model,n=len(tab),QLIKE_eq8=tab.QLIKE_eq8.mean())
        for metric,key in zip(LOSSES,['QLIKE','SE','AE']):
            row[metric]=tab[key].mean()
            row[metric+'_drop_pct']=100*(1-row[metric]/base[key].mean())
            if model=='HAR': continue
            d=base[key].to_numpy()-tab[key].to_numpy()
            if key=='QLIKE':
                np.testing.assert_allclose(d,base.QLIKE_eq8-tab.QLIKE_eq8,rtol=0,atol=1e-12)
            # h=1 reference comparison. No HAC correction. Two-sided normal approximation.
            stat=d.mean()*sqrt(len(d))/d.std(ddof=1)
            p=erfc(abs(stat)/sqrt(2))
            paper=ref.loc[model,'DM_'+metric]
            dm.append(dict(model=model,loss=metric,n=len(d),mean_diff=d.mean(),sd_diff=d.std(ddof=1),
                           DM=stat,p_normal_two_sided=p,paper_DM=paper,delta=stat-paper))
            comp.append(comparison(3,'h1',model,'DM_'+metric,stat,paper))
        stats.append(row)
    save('predictions',pred)
    save('metrics',stats)
    save('table3_h1_DM',dm)
    return comp

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    def save(name,rows):
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g')
    data0,info=data()
    dates=data0.date.to_numpy()
    y=data0.RV.to_numpy()
    check(len(y)==CFG['window_raw']+CFG['n_test'] and CFG['horizon']==1,'This run is h=1 only')
    save('sample',data0)
    x=features(y)
    feat=pd.DataFrame(x,columns=PERIODS)
    feat.insert(0,'origin_date',dates[21:])
    feat['target_date']=list(dates[22:])+[None]
    feat['actual']=np.r_[y[22:],np.nan]
    feat['phase']=['pretest']*2721+['test']*900+['no_label']
    save('features',feat)
    # Generate all live forecasts before reconstructing any paper tables.
    long=rolling(y,dates)
    check(long.groupby('model').size().eq(900).all() and len(long)==3600,'Incomplete forecasts')
    check(long.target_date.nunique()==900 and long.target_date.iloc[0]=='2016-04-21' and
          long.origin_date.iloc[0]=='2016-04-20' and long.target_date.iloc[-1]=='2019-12-31','Test dates')
    check((long.last_label_date==long.origin_date).all() and (long.origin_date<long.target_date).all(),'Lookahead')
    save('daily_detail',long)
    save('first_window',long.iloc[:4])
    ref=pd.read_csv(CONFIG/'paper_h1.csv').set_index('model')
    comp=insample(y,ref,save)+evaluate(long,ref,save)
    save('paper_comparison',comp)
    info.update(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                complete_features=len(x),pairs=len(x)-1,forecasts=len(long),
                nonpositive=int((long.forecast<=0).sum()), first_target=long.target_date.iloc[0],
                last_target=long.target_date.iloc[-1], table_matches={str(t):sum(r['match_3dp'] for r in comp if r['table']==t) for t in (1,2,3)})
    (out/'audit.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps(info,indent=2))
    print(pd.read_csv(out/'metrics.csv').to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=BASE/'rerun',help='Output directory. Delivered results/ is read-only by convention.')
    main(ap.parse_args().out)
