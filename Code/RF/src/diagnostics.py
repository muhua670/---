"""Paired checks for the number of candidate features. Validation data alone."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from summarize import save
out=Path(sys.argv[1])
s=pd.read_csv(out/'all_scores.csv')
s=s[s.period=='all']
rows=[]
for (seed,trees),g in s.groupby(['seed','trees']):
    best=g.sort_values('MSE').drop_duplicates('max_features').set_index('max_features')
    row={'seed':seed,'trees':trees}
    for m in [1,2,3]:
        row[f'best_leaf_m{m}']=int(best.loc[m,'min_samples_leaf'])
        row[f'best_mse_m{m}']=best.loc[m,'MSE']
    row['rf_winner_m']=best.loc[[1,2],'MSE'].idxmin()
    row['lowest_mse_m_including_Bagging']=best.MSE.idxmin()
    rows.append(row)
save(pd.DataFrame(rows),out,'best_by_m.csv')
p=pd.read_csv(out/'paired_daily.csv')
p=p[(p.seed==42)&(p.trees==128)&(p.base_m==1)&(p.alternative_m==2)&(p.min_samples_leaf==10)].copy()
p['MSE_gain_if_day_omitted']=(p.SE_gain.sum()-p.SE_gain)/(len(p)-1)
save(p.iloc[np.argsort(-p.SE_gain.abs().values)],out,'influence_m1_m2_leaf10.csv')
summary=pd.read_csv(out/'paired_summary.csv')
q=summary.loc[(summary.period=='all')&(summary.base_m==1)&(summary.alternative_m==2)]
save(q[['seed','trees','min_samples_leaf','base_MSE','alternative_MSE','MSE_gain','relative_MSE_gain_pct','days_alternative_better','ties']],out,'compare_m1_m2.csv')
print('Matching leaves: positive = m2 lower MSE')
print(q.pivot(index=['seed','trees'],columns='min_samples_leaf',values='MSE_gain').to_string())
print('Best within each m (diagnostic only)')
print(pd.DataFrame(rows).to_string(index=False))
