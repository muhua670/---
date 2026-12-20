"""Extract the historical subset from the unmodified HAR input if supplied.
Without arguments, only the packaged PRETEST observations are read.
"""
from pathlib import Path
import hashlib, json, sys
import pandas as pd
import numpy as np

BASE=Path(__file__).resolve().parents[1]
CFG=json.loads((BASE/'config/grid.json').read_text())
DATA=BASE/'data'

def require(ok,reason):
    if not ok: raise ValueError(reason)

def extract(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==CFG['source_sha256'],'Check source version')
    # Retain the source date, with no timezone conversion. Discard all test rows.
    f=pd.read_csv(path, dtype=str,usecols=['Var1','Symbol','rv5'])
    f['date']=f.Var1.str[:10]
    f=f.loc[(f.Symbol=='SSEC') & f.date.between(CFG['history_start'],CFG['validation_end']),['date','rv5']].sort_values('date')
    f.to_csv(DATA/'pretest.csv',index=False)

def design():
    a=pd.read_csv(DATA/'pretest.csv')
    date=a.date
    require(len(a)==2743 and date.is_unique and date.is_monotonic_increasing,'Bad date index')
    require(date.iat[0]==CFG['history_start'] and date.iat[-1]==CFG['validation_end'],'Unexpected date range')
    y=a.rv5.astype(float)*CFG['scale']
    require(np.all(np.isfinite(y)&(y>0)),'RV must be positive')
    x={f'RV_{w}d':y.rolling(w).mean() for w in CFG['feature_windows']}
    tab=pd.DataFrame(dict(origin_date=date,target_date=date.shift(-1),**x,actual_RV=y.shift(-1))).iloc[21:-1].reset_index(drop=True)
    tab['split']=np.select([tab.target_date<CFG['validation_start'],tab.target_date<CFG['block2_start']],['train','A'],default='B')
    require(tab.split.value_counts().to_dict()=={'train':2221,'A':250,'B':250},'Incorrect partition')
    require(tab.target_date.iloc[[0,2220,2221,2470,2471,-1]].tolist()==['2005-02-03','2014-04-03','2014-04-04','2015-04-14','2015-04-15','2016-04-20'],'Unexpected boundary dates')
    require((tab.origin_date<tab.target_date).all() and not tab.isna().any().any(),'Time alignment')
    np.testing.assert_array_equal(tab.target_date.iloc[:-1],tab.origin_date.iloc[1:])
    np.testing.assert_array_equal(tab.actual_RV.iloc[:-1],tab.RV_1d.iloc[1:])
    return tab

if __name__=='__main__':
    if len(sys.argv)>1: extract(Path(sys.argv[1]))
    t=design()
    print(t.groupby('split',sort=False).target_date.agg(['min','max','size']))
