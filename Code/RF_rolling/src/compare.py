"""Three questions, seven prespecified pairs, paired daily loss differences.
A positive number is an advantage for the second model (the candidate).
"""
from pathlib import Path
import argparse,json
from math import sqrt,erfc
import numpy as np,pandas as pd
from rolling import BASE,HAR,RF,MODELS,save,source,require

PAIRS=[('RQ1','HAR','RF')]+[('RQ2','RF',n) for n in RF[1:]]+[('RQ3',h,f) for h,f in zip(HAR[1:],RF[1:])]
METRICS=['MSE','MAE','QLIKE']
def dm(x,lag):
    n=len(x);mu=np.mean(x);v=x-mu
    if lag==0:
        var=x.var(ddof=1)
    else:
        var=(v@v+2*sum((1-k/(lag+1))*(v[k:]@v[:-k]) for k in range(1,lag+1)))/n
    require(var>0,'Zero or negative variance')
    stat=mu*sqrt(n/var)
    return stat,erfc(abs(stat)/sqrt(2))
def holm(p):
    # Each loss has 7 planned model comparisons. Supplemental adjustment.
    i=np.argsort(p); ans=np.empty(len(p))
    ans[i]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[i]*np.arange(len(p),0,-1)))
    return ans
def run(out):
    dates,rv=source()
    df=pd.read_csv(out/'predictions.csv')
    np.testing.assert_array_equal(df.target_date,dates[-900:])
    np.testing.assert_array_equal(df.origin_date,dates[-901:-1])
    np.testing.assert_allclose(df.actual,rv[-900:],atol=1e-12,rtol=0)
    a=df.actual.to_numpy();n=len(a)
    require(n==900 and df.target_date.is_unique and (df[MODELS]>0).all().all(),'Invalid score panel')
    # This classification is used ONLY after forecasts are frozen.
    hi=np.zeros(n,dtype=bool)
    hi[np.argsort(-a,kind='stable')[:90]]=True
    masks={'all':np.ones(n,dtype=bool),'top90':hi,'other810':~hi}
    for year in ['2016','2017','2018','2019']:
        masks[year]=df.target_date.str.startswith(year).to_numpy()
    pre95=float(np.quantile(rv[:2743],.95,method='hazen'))
    info=dict(pretest_p95=pre95,test_above_pretest_p95=int((a>pre95).sum()),test_max=float(a.max()),
        high_group_min=float(a[hi].min()),rest_max=float(a[~hi].max()),high_group_n=int(hi.sum()))
    (out/'regimes.json').write_text(json.dumps(info,indent=2)+'\n')
    losses={};overview=[];daily=[]
    for model in MODELS:
        p=df[model].to_numpy()
        e=a-p;r=a/p
        loss=dict(MSE=e*e,MAE=abs(e),QLIKE=r-np.log(r)-1)
        alt=np.log(p)+r
        np.testing.assert_allclose(alt-loss['QLIKE'],np.log(a)+1,atol=1e-12,rtol=0)
        losses[model]=loss
        daily.append(df[['target_date','origin_date','actual']].assign(model=model,forecast=p,error=e,SE=loss['MSE'],
            AE=loss['MAE'],QLIKE=loss['QLIKE'],QLIKE_eq8=alt,high_expost=hi))
        for seg,mask in masks.items():
            overview.append(dict(model=model,period=seg,N=mask.sum(),**{k:x[mask].mean() for k,x in loss.items()},
                RMSE=sqrt(loss['MSE'][mask].mean()),QLIKE_eq8=alt[mask].mean(),avg_forecast=p[mask].mean(),
                avg_actual=a[mask].mean(),bias_forecast_minus_actual=-e[mask].mean(),days_underforecast=(e[mask]>0).sum()))
    scores=pd.DataFrame(overview)
    for m in METRICS:scores[m+'_rank']=scores.groupby('period')[m].rank(method='min').astype(int)
    save(pd.concat(daily).sort_values(['target_date','model']),'daily_losses',out)
    save(scores[scores.period=='all'].sort_values('MSE'),'metrics',out)
    save(scores[scores.period!='all'],'metrics_periods',out)
    comparisons=[];details=[];contrib=[]
    for q,b,c in PAIRS:
        detail=df[['target_date','actual']].assign(question=q,base=b,candidate=c,base_fcst=df[b],candidate_fcst=df[c],high_expost=hi)
        for m in METRICS:
            left=losses[b][m];right=losses[c][m];d=left-right
            detail[m+'_gain']=d
            detail[m+'_cum_gain']=np.cumsum(d)
            ix=np.argmax(abs(d))
            row=dict(question=q,base=b,candidate=c,loss=m,N=n,base_loss=left.mean(),candidate_loss=right.mean(),
                gain=d.mean(),gain_pct=100*d.mean()/left.mean(),wins=(d>0).sum(),ties=(d==0).sum(),
                biggest_gap_date=df.target_date.iloc[ix],gain_excl_largest_abs_day=(d.sum()-d[ix])/(n-1))
            for lag in [0,1,5,10,22]:
                tag='simple' if lag==0 else 'HAC'+str(lag)
                row['DM_'+tag],row['p_'+tag]=dm(d,lag)
            comparisons.append(row)
            for seg,mask in masks.items():
                if seg=='all':continue
                contrib.append(dict(question=q,base=b,candidate=c,loss=m,period=seg,N=int(mask.sum()),
                    base_loss=left[mask].mean(),candidate_loss=right[mask].mean(),gain=d[mask].mean(),
                    gain_pct=100*d[mask].mean()/left[mask].mean(),contribution_full_mean=d[mask].sum()/n,
                    wins=int((d[mask]>0).sum())))
        details.append(detail)
        np.testing.assert_allclose(detail.MSE_gain,detail.actual.sub(detail.base_fcst)**2-detail.actual.sub(detail.candidate_fcst)**2)
    s=pd.DataFrame(comparisons)
    s['p_HAC5_Holm7']=s.groupby('loss').p_HAC5.transform(holm)
    s['p_HAC5_Holm21']=holm(s.p_HAC5.to_numpy())
    save(s,'comparisons',out)
    save(pd.concat(details,ignore_index=True),'paired_daily',out)
    save(pd.DataFrame(contrib),'paired_periods',out)
    audit=pd.read_csv(out/'windows.csv')
    measures=[]
    for idx,rule in enumerate(['raw','TR1','TR2','TR3']):
        t=audit[audit.rule==rule]
        measures.append(dict(model=RF[idx],days_input_capped=(t[['raw_D','raw_W','raw_M']].values!=t[['live_D','live_W','live_M']].values).any(1).sum(),
            mean_labels_capped=t.capped_labels.mean(),min_labels=t.capped_labels.min(),max_labels=t.capped_labels.max(),
            mean_tree_sd=t.tree_sd.mean(),mean_change_vs_RF=(df[RF[idx]]-df.RF).mean(),
            days_below_RF=int((df[RF[idx]]<df.RF).sum())))
    save(pd.DataFrame(measures),'truncation_audit',out)
    print(scores[scores.period=='all'].sort_values('MSE').to_string(index=False))
    print(s[['question','base','candidate','loss','gain_pct','wins','DM_simple','p_simple','DM_HAC5','p_HAC5','p_HAC5_Holm7']].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=BASE/'rerun')
    run(p.parse_args().out.resolve())
