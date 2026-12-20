"""Fresh, alternative checks using pandas rolling and hand-coded Hazen quantiles."""
from pathlib import Path
import sys, json, argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm
BASE=Path(__file__).resolve().parents[1]
def check(v,msg):
    if not v:raise ValueError(msg)
def same(x,y,tol=1e-10):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def verify(d,refit):
    a=pd.read_csv(BASE/'data/SSEC_OxfordMan_all.csv')
    a=a.loc[(a.Symbol=='SSEC')&a.Var1.str[:10].between('2005-01-04','2019-12-31')].sort_values('Var1').reset_index(drop=True)
    v=a.rv5*1e4
    t=a.Var1.str[:10].values
    p=pd.read_csv(d/'predictions.csv')
    ref=pd.read_csv(BASE/'data/har_reference.csv')
    w=pd.read_csv(d/'windows.csv')
    check(len(p)==900 and p.target_date.is_unique and len(w)==3600,'Rows')
    np.testing.assert_array_equal(p.origin_date,t[2742:-1])
    np.testing.assert_array_equal(p.target_date,t[2743:])
    same(p.actual,v.iloc[-900:])
    same(p.iloc[:,3:7],ref.iloc[:,3:])
    np.testing.assert_array_equal(w.history_start,t[:900].repeat(4))
    np.testing.assert_array_equal(w.first_feature,t[21:921].repeat(4))
    np.testing.assert_array_equal(w.first_label,t[22:922].repeat(4))
    np.testing.assert_array_equal(w.last_train_feature,t[2741:-2].repeat(4))
    np.testing.assert_array_equal(w.last_label_date,t[2742:-1].repeat(4))
    check((w.n_train==2721).all() and (w.last_label_date<w.target_date).all(),'Training dates')
    same(w.last_train_label,w.live_D)
    print('PASS 900 dates and all 3,600 HAR references. All training cutoffs precede targets.')
    bank=np.load(d/'trees.npz',allow_pickle=False)
    cols=list(p.columns[3:])
    for m in cols[4:]:
        check(bank[m].shape==(900,128),'Tree count')
        same(bank[m].mean(axis=1),p[m])
    print('PASS 460,800 per-tree predictions reproduce all 3,600 RF forecasts.')
    features=np.column_stack([v,v.rolling(5).mean(),v.rolling(22).mean()])[21:]
    seen=[]
    for i in range(900):
        X=features[i:i+2722];s=np.sort(X,axis=0)
        def quant(q):
            ix=len(X)*q-.5
            j=int(ix)
            return s[j]+(ix-j)*(s[j+1]-s[j])
        caps=np.stack([quant(.95),X.mean(0)+2*X.std(0,ddof=1),quant(.75)*2.5-1.5*quant(.25)])
        seen.append(caps)
        if refit and i in {0,449,899}:
            for k in range(4):
                z=X if k==0 else np.minimum(X,caps[k-1])
                targets=z[1:,0]
                rf=RandomForestRegressor(max_features=2,min_samples_leaf=10,
                    n_estimators=128,max_depth=None,criterion='squared_error',
                    bootstrap=True,random_state=42,n_jobs=1)
                rf.fit(z[:-1],targets)
                same(rf.predict(z[-1:])[0],p[cols[4+k]].iat[i])
                same([tr.predict(z[-1:])[0] for tr in rf.estimators_],bank[cols[4+k]][i])
    same(np.stack(seen),w.loc[w.rule!='raw',['cap_D','cap_W','cap_M']].values.reshape(900,3,3))
    print('PASS all 8,100 column caps from separate quantile calculation.')
    if refit:print('PASS 12 independent refits (first, 450th and last origins), all individual trees checked.')
    scores=pd.read_csv(d/'metrics.csv').set_index('model')
    tests=pd.read_csv(d/'comparisons.csv')
    check(len(tests)==21 and len(scores)==8,'Expected 21 tests and 8 models')
    losses={}
    for m in cols:
        y=p.actual.values;f=p[m].values
        r=y/f
        losses[m]=dict(MSE=(y-f)**2,MAE=abs(y-f),QLIKE=r-1-np.log(r))
        for k,x in losses[m].items():same(x.mean(),scores.loc[m,k])
    for row in tests.itertuples():
        diff=losses[row.base][row.loss]-losses[row.candidate][row.loss]
        same(row.gain,diff.mean())
        u=diff-diff.mean()
        # Moving sums give the Bartlett long-run variance with zero padding.
        for L in [1,5,10,22]:
            sums=np.convolve(u,np.ones(L+1))
            stat=diff.sum()/np.sqrt(sums@sums/(L+1))
            same(getattr(row,'DM_HAC'+str(L)),stat)
            same(getattr(row,'p_HAC'+str(L)),2*norm.sf(abs(stat)))
    print('PASS 24 mean losses, 21 contrasts and 84 HAC checks.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'results')
    p.add_argument('--refit',action='store_true')
    opt=p.parse_args()
    verify(opt.out.resolve(),opt.refit)
