"""First validation day example: paired bootstraps, same leaf size, change only m.
Record the features actually used by the 128 trees. Candidate draws are not observable.
"""
import argparse
import numpy as np
import pandas as pd
from fit import forest
from prepare import BASE, CFG, design, require

def run(out):
    t=design()
    j=2221
    x=t[['RV_1d','RV_5d','RV_22d']].to_numpy()
    y=t.actual_RV.to_numpy()
    records=[]
    for m in [1,2,3]:
        f=forest(m,10,42,128).fit(x[:j],y[:j])
        if m==1: draws=f.estimators_samples_
        for k,(tree,samples) in enumerate(zip(f.estimators_,f.estimators_samples_)):
            np.testing.assert_array_equal(draws[k],samples)
            nodes=tree.tree_.feature
            counts=np.bincount(nodes[nodes>=0],minlength=3)
            require(tree.max_features_==m,'Unexpected mtry')
            records.append(dict(target_date=t.target_date.iat[j],m=m,leaf=10,tree=k+1,seed=tree.random_state,
                root=['D','W','M'][nodes[0]],root_threshold=tree.tree_.threshold[0],
                n_D=counts[0],n_W=counts[1],n_M=counts[2],unique_features=int((counts>0).sum()),
                depth=tree.tree_.max_depth,prediction=tree.predict(x[j:j+1])[0]))
    detail=pd.DataFrame(records)
    detail.to_csv(out/'first_day_nodes.csv',index=False,float_format='%.15g')
    a=detail.groupby('m').agg(mean_prediction=('prediction','mean'),trees_using_all_three=('unique_features',lambda a:(a==3).sum()),
        mean_depth=('depth','mean'),split_D=('n_D','sum'),split_W=('n_W','sum'),split_M=('n_M','sum'))
    allinfo=pd.crosstab(detail.m,detail.root).add_prefix('root_').join(a)
    allinfo.to_csv(out/'first_day_summary.csv',float_format='%.15g')
    print(allinfo.to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    from pathlib import Path
    p.add_argument('--out',type=Path,default=BASE/'rerun')
    folder=p.parse_args().out.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    run(folder)
