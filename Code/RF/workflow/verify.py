"""Audit packaged scores and selected validation origins. Run from any directory.
The independent fits use scikit-learn's public API, not the saved forest means.
"""
from pathlib import Path
import os, sys, json, argparse
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'src'))
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from prepare import design, require, DATA

def compare(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)

def check(out,refit):
    s=design()
    v=s.iloc[2221:].reset_index(drop=True)
    np.testing.assert_array_equal(v.target_date,pd.read_csv(out/'primary_predictions.csv').target_date)
    require(v.target_date.max()=='2016-04-20','Date leakage')
    a=pd.read_csv(out/'validation_daily.csv')
    agg=pd.read_csv(out/'all_scores.csv')
    require(len(a)==18000 and len(agg)==108 and a.train_target_end.equals(a.origin_date),'Panel dimensions / cutoff')
    require(agg.groupby(['seed','trees','period']).size().eq(9).all(),'Missing configurations')
    b=np.load(out/'trees.npz',allow_pickle=False)
    require(len(b.files)==18,'Tree file count')
    x=s[['RV_1d','RV_5d','RV_22d']].to_numpy()
    y=s.actual_RV.to_numpy()
    compare(b['s42_m2_l20'][0,:128],pd.read_csv(DATA/'reference_first128.csv').tree_prediction)
    print('PASS historical first day 128-tree check, m=2 and leaf=20')
    ranking={}
    for (seed,nt,m,l),g in a.groupby(['seed','trees','max_features','min_samples_leaf']):
        key=f's{seed}_m{m}_l{l}'
        require(b[key].shape==(500,192),'Tree count')
        np.testing.assert_array_equal(g.target_date,v.target_date)
        np.testing.assert_array_equal(g.origin_date,v.origin_date)
        np.testing.assert_array_equal(g.n_train,np.arange(2221,2721))
        compare(g.actual_RV,v.actual_RV)
        p=b[key][:,:nt].mean(1)
        compare(p,g.prediction)
        e=v.actual_RV.values-p
        z=v.actual_RV.values/p
        loss=np.c_[e*e,abs(e),z-1-np.log(z)]
        compare(g[['SE','AE','QLIKE']],loss)
        compare(g.QLIKE_eq8-g.QLIKE,1+np.log(v.actual_RV))
        for part,sl in [('A',slice(0,250)),('B',slice(250,None)),('all',slice(None))]:
            row=agg[(agg.seed==seed)&(agg.trees==nt)&(agg.max_features==m)&(agg.min_samples_leaf==l)&(agg.period==part)]
            require(len(row)==1,'Duplicate rows')
            compare(row[['MSE','MAE','QLIKE']].values[0],loss[sl].mean(0))
        if seed==42 and nt==128 and m<3: ranking[(m,l)]=loss[:,0].mean()
    params=json.loads((out/'selected_rf.json').read_text())['params']
    selection=min(ranking,key=ranking.get)
    require(selection==(params['max_features'],params['min_samples_leaf']),'Wrong selection')
    require(type(params['max_features']) is int,'Use integer, not fraction')
    print('PASS 18,000 forecasts, errors and all 108 aggregate rows. Primary selection:',selection)
    if refit:
        count=0
        max_delta=0.
        for i in [0,250,499]:
            j=2221+i
            for m in (1,2,3):
                for l in (10,20,50):
                    # Direct 128-tree model. Public fit/predict with only known observations.
                    rf=RandomForestRegressor(n_estimators=128,max_features=m,min_samples_leaf=l,
                        random_state=42,bootstrap=True,criterion='squared_error',max_depth=None,n_jobs=1)
                    rf.fit(x[:j],y[:j])
                    p=rf.predict(x[j:j+1])[0]
                    trees=np.array([t.predict(x[j:j+1])[0] for t in rf.estimators_])
                    ref=b[f's42_m{m}_l{l}'][i,:128]
                    compare(ref,trees)
                    compare(p,ref.mean())
                    max_delta=max(max_delta,abs(p-ref.mean()))
                    count+=1
        # Check a freshly fitted 192-tree forest under the second seed for the selected hyperparameters.
        m,l=selection
        i=249
        j=2221+i
        rf=RandomForestRegressor(n_estimators=192,max_features=m,min_samples_leaf=l,
            random_state=2026,bootstrap=True,criterion='squared_error',max_depth=None,n_jobs=1)
        rf.fit(x[:j],y[:j])
        ref=b[f's2026_m{m}_l{l}'][i]
        compare([t.predict(x[j:j+1])[0] for t in rf.estimators_],ref)
        print('PASS',count,'fresh 128-tree models vs prefixes. Max forecast discrepancy:',max_delta)
        print('PASS independent 192-tree check at seed 2026')
    print('PASS no target later than',v.target_date.max())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'results')
    p.add_argument('--refit',action='store_true')
    args=p.parse_args()
    check(args.out,args.refit)
