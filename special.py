"""Unsupervised anomaly detection and chronological forecasts with honest holdouts."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from evidence import plot
from questions import identifier

def detect_mode(prompt):
    import re
    q=prompt.lower()
    if re.search(r'\b(anomaly|anomalies|outliers|unusual records)\b',q):return 'Anomaly detection'
    if re.search(r'\bforecast\b|predict .*next (month|week|year|quarter|day)s?\b',q):return 'Forecast'
    return None

def run_special(d,r,out):
    task=r['task']; p=r['plan']
    if task=='Anomaly detection':
        nums=[k for k in d.select_dtypes('number') if not identifier(k) and d[k].nunique()>1 and k!=p.get('target')]
        if len(d)<30 or not nums:raise ValueError('Anomaly detection needs at least 30 rows and a varying numeric feature.')
        nums=nums[:50]
        x=d[nums].fillna(d[nums].median()).fillna(0).to_numpy(float)
        model=IsolationForest(n_estimators=60,random_state=42,contamination=.05,n_jobs=1)
        model.fit(x)
        result=d.copy()
        result['anomaly_score']=(-model.score_samples(x))
        result['is_anomaly']=model.predict(x)==-1
        result.to_csv(out/'anomalies.csv',index=False)
        n=int(result.is_anomaly.sum())
        r['facts'].append(['Flagged rows',str(n)])
        r['findings'].append(f'Isolation Forest flagged {n:,} of {len(d):,} observations using a 5% contamination setting. These are unusual observations, not confirmed fraud or errors.')
        plot(r,'Anomaly screening',pd.Series({'Flagged':n,'Other':len(d)-n}),'pie')
        r['notes'].append('Unsupervised screening uses the full data and no ground-truth anomaly labels.')
        return
    dt=p.get('date'); target=p.get('measure') or p.get('target')
    if not dt or not target or target not in d or not pd.api.types.is_numeric_dtype(d[target]):raise ValueError('Forecasting needs an identifiable date field and requested numerical measure.')
    date=pd.to_datetime(d[dt],errors='coerce',utc=True)
    q=pd.DataFrame({'month':date.dt.strftime('%Y-%m'),'y':d[target]}).dropna()
    values=q.groupby('month').y.sum().sort_index()
    if len(values)<10:raise ValueError('Supply at least 10 months of recorded numeric data for a chronological holdout.')
    idx=pd.period_range(values.index[0],values.index[-1],freq='M')
    if len(idx)!=len(values):raise ValueError('Forecast requires consecutive observed months. Missing months are not automatically treated as zero.')
    n=len(values);test=max(2,n//5);train=values.iloc[:-test]
    x=np.arange(len(train)); future=np.arange(len(train),n)
    trend=np.polyfit(x,train.to_numpy(),1)
    candidates={'Last month':np.repeat(train.iloc[-1],test),'Linear trend':np.polyval(trend,future),'Trailing 3-month mean':np.repeat(train.tail(3).mean(),test)}
    scores={k:float(np.mean(np.abs(y-values.tail(test).to_numpy()))) for k,y in candidates.items()}
    # Select by validation window, then forecast using all observed months.
    best=min(scores,key=scores.get)
    horizon=3;newdates=[str(idx[-1]+i) for i in range(1,horizon+1)]
    if best=='Linear trend':forecast=np.polyval(np.polyfit(np.arange(n),values.to_numpy(),1),np.arange(n,n+horizon))
    elif best=='Last month':forecast=np.repeat(values.iloc[-1],horizon)
    else:forecast=np.repeat(values.tail(3).mean(),horizon)
    pd.DataFrame({'month':newdates,'forecast':forecast}).to_csv(out/'forecast.csv',index=False)
    r['facts'].append(['Observed months',str(n)])
    r['findings'].append(f'{best} had the lowest chronological validation MAE ({scores[best]:,.2f}). Next three monthly totals: '+', '.join(f'{k}: {v:,.2f}' for k,v in zip(newdates,forecast))+'.')
    r['notes'].append(f'Forecast sums {target} by month. Last {test} months served as a validation window for all three methods, so there is no independent second test. Forecast uncertainty and seasonality are not estimated.')
    plot(r,'Historical monthly '+target,values.tail(24),'line',target,24)
    plot(r,'Forecast monthly '+target,pd.Series(forecast,index=newdates),'line',target)
