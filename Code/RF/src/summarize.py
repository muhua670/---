"""Compute the prespecified validation ranking and paired diagnostics from tree outputs."""
from pathlib import Path
import argparse, json
import numpy as np, pandas as pd
from prepare import CFG as C, BASE, design, require

KEY=['seed','trees','max_features','min_samples_leaf']
MODELS=['RF','Bagging']

def save(frame,out,name):
    frame.to_csv(out/name,index=False,float_format='%.15g',encoding='utf-8-sig')

def build_panel(out):
    data=design()
    val=data.loc[data.split.ne('train')].copy()
    dates=val[['origin_date','target_date','split']].copy()
    dates['n_train']=val.index.to_numpy()
    dates['train_target_end']=data.target_date.iloc[val.index-1].values
    require(dates.train_target_end.equals(dates.origin_date),'Training cutoff should equal forecast origin')
    y=val.actual_RV.to_numpy()
    parts=[]
    with np.load(out/'trees.npz',allow_pickle=False) as bank:
        for seed in [C['seed'],C['check_seed']]:
            for trees in [C['n_estimators'],C['check_estimators']]:
                for m in C['main_max_features']+[C['bagging_max_features']]:
                    for leaf in C['leaf_sizes']:
                        forest=bank[f's{seed}_m{m}_l{leaf}'][:,:trees]
                        require(forest.shape==(500,trees) and (forest>0).all() and np.isfinite(forest).all(),'Invalid trees')
                        p=forest.mean(axis=1)
                        e=y-p
                        ratio=y/p
                        panel=dates.assign(seed=seed,trees=trees,model='RF' if m in C['main_max_features'] else 'Bagging',
                            max_features=m,min_samples_leaf=leaf,actual_RV=y,prediction=p,error=e,
                            SE=e**2,AE=np.abs(e),QLIKE=ratio-np.log(ratio)-1,QLIKE_eq8=np.log(p)+ratio,
                            tree_variance=forest.var(axis=1,ddof=0),avg_tree_SE=((forest-y[:,None])**2).mean(axis=1))
                        np.testing.assert_allclose(panel.SE,panel.avg_tree_SE-panel.tree_variance,rtol=2e-11,atol=1e-10)
                        parts.append(panel)
    a=pd.concat(parts,ignore_index=True)
    require(len(a)==18000 and not a.duplicated(KEY+['target_date']).any(),'Incomplete panel')
    return a

def summarize(panel):
    keys=KEY+['model']
    summary=[]
    for block in ['all','A','B']:
        p=panel if block=='all' else panel[panel.split==block]
        t=p.groupby(keys,as_index=False).agg(N=('SE','size'),MSE=('SE','mean'),MAE=('AE','mean'),
            QLIKE=('QLIKE','mean'),QLIKE_eq8=('QLIKE_eq8','mean'),avg_tree_MSE=('avg_tree_SE','mean'),
            avg_tree_variance=('tree_variance','mean'),mean_error=('error','mean'))
        t['period']=block
        t['rank_all_9']=t.groupby(['seed','trees']).MSE.rank(method='min').astype(int)
        t['rank_within_model']=t.groupby(['seed','trees','model']).MSE.rank(method='min').astype(int)
        summary.append(t)
    return pd.concat(summary,ignore_index=True).sort_values(['seed','trees','period','rank_all_9'])

def lock(summary,out):
    # Only 6 RF configurations, primary seed and tree count, full 500-day mean.
    t=summary[
        (summary.seed==C['seed'])&(summary.trees==C['n_estimators'])]
    primary=t[t.period=='all'].copy().sort_values('MSE')
    for block in ['A','B']:
        other=t[t.period==block].set_index(['max_features','min_samples_leaf'])
        for field in ['MSE','MAE','QLIKE']:
            primary[field+'_'+block]=[other.loc[(m,l),field] for m,l in zip(primary.max_features,primary.min_samples_leaf)]
    np.testing.assert_allclose(primary.MSE,(primary.MSE_A+primary.MSE_B)/2,atol=1e-12,rtol=0)
    save(primary,out,'primary_ranking.csv')
    chosen=primary[primary.model=='RF'].iloc[0]
    params=dict(n_estimators=C['n_estimators'],criterion=C['criterion'],max_features=int(chosen.max_features),
        min_samples_leaf=int(chosen.min_samples_leaf),bootstrap=C['bootstrap'],max_depth=C['max_depth'],
        random_state=C['seed'],min_samples_split=C['min_samples_split'],max_samples=C['max_samples'],n_jobs=1)
    selection=dict(estimator='sklearn.ensemble.RandomForestRegressor',params=params,rule=C['selection'],
                  validation_end=C['validation_end'],validation_MSE=chosen.MSE,
                  validation_MAE=chosen.MAE,validation_QLIKE=chosen.QLIKE)
    (out/'selected_rf.json').write_text(json.dumps(selection,indent=2)+'\n')
    return primary

def paired(panel,out):
    # Positive gain for (a, b) means b beats a by reducing squared loss.
    daily=[]; aggregate=[]
    for (seed,trees,leaf),z in panel.groupby(['seed','trees','min_samples_leaf']):
        groups={m:g.sort_values('target_date').reset_index(drop=True) for m,g in z.groupby('max_features')}
        for a,b in [(1,2),(1,3),(2,3)]:
            left,right=groups[a],groups[b]
            require(left.target_date.equals(right.target_date),'unpaired dates')
            delta=left.SE-right.SE
            rec=dict(seed=seed,trees=trees,min_samples_leaf=leaf,base_m=a,alternative_m=b)
            pairs=left[['target_date','split','actual_RV']].assign(**rec,base_prediction=left.prediction,
                alternative_prediction=right.prediction,SE_gain=delta,cumulative_SE_gain=delta.cumsum(),
                AE_gain=left.AE-right.AE,QLIKE_gain=left.QLIKE-right.QLIKE)
            daily.append(pairs)
            for block in ['all','A','B']:
                s=pairs if block=='all' else pairs.loc[pairs.split==block]
                ix=s.index
                gain=s.SE_gain
                largest=gain.abs().idxmax()
                aggregate.append(dict(**rec,period=block,N=len(s),base_MSE=left.SE.loc[ix].mean(),
                    alternative_MSE=right.SE.loc[ix].mean(),MSE_gain=gain.mean(),
                    relative_MSE_gain_pct=100*gain.mean()/left.SE.loc[ix].mean(),
                    MAE_gain=s.AE_gain.mean(),QLIKE_gain=s.QLIKE_gain.mean(),
                    days_alternative_better=(gain>0).sum(),ties=(gain==0).sum(),
                    largest_abs_gap_day=s.target_date.at[largest],SE_gain_that_day=gain.at[largest],
                    gain_excluding_that_day=(gain.sum()-gain.at[largest])/(len(s)-1)))
    save(pd.concat(daily,ignore_index=True),out,'paired_daily.csv')
    save(pd.DataFrame(aggregate),out,'paired_summary.csv')

def run(out):
    panel=build_panel(out)
    summary=summarize(panel)
    save(panel,out,'validation_daily.csv')
    save(summary,out,'all_scores.csv')
    primary=lock(summary,out)
    paired(panel,out)
    wins=summary[(summary.rank_within_model==1)&(summary.period=='all')]
    save(wins,out,'stability_winners.csv')
    p=panel[(panel.seed==C['seed'])&(panel.trees==C['n_estimators'])]
    wide=p.pivot(index=['origin_date','target_date','split','n_train','actual_RV'],
        columns=['max_features','min_samples_leaf'],values='prediction')
    wide.columns=[f'm{m}_leaf{leaf}' for m,leaf in wide.columns]
    save(wide.reset_index(),out,'primary_predictions.csv')
    print(primary[['model','max_features','min_samples_leaf','MSE','MSE_A','MSE_B','MAE','QLIKE']].to_string(index=False))
    print('Winners by scenario')
    print(wins[KEY+['model','MSE','MAE','QLIKE']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'rerun')
    run(p.parse_args().out.resolve())
