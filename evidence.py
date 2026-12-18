"""Descriptive evidence and statistical checks. No generated code or invented findings."""
import re
import numpy as np
import pandas as pd
from scipy import stats
from intake import norm
from questions import identifier, status_values, LEAK, FLAGS, DATES

def clean_label(x):
    return str(x).replace('\n',' ')[:90]

def plot(r,title,series,kind='bar',unit='count',limit=12):
    series=series.dropna()
    if series.empty: return
    s=series.iloc[:limit]
    if len(series)>limit and unit=='count' and kind!='line':
        s=pd.concat([s,pd.Series({'All other groups':series.iloc[limit:].sum()})])
    r['charts'].append(dict(title=title,kind=kind,unit=unit,labels=[clean_label(k) for k in s.index],values=[float(v) for v in s]))

def stat(r,name,value):
    r['facts'].append([name,str(value)])

def bucket(s):
    if pd.api.types.is_numeric_dtype(s) and s.nunique()>8:
        return pd.qcut(s.astype(float),4,duplicates='drop',precision=2).astype('string')
    return s.astype('string')

def safe_feature(k,p):
    n=norm(k)
    return bool(k not in (p['id'],p['reason'],p['status'],p['target']) and not identifier(k)
                and not re.search(r'(email|address|fullname|contactnumber|password|phone|^name$|^unnamed|^prediction$|^split$)',n)
                and not (p['subscription'] and (n in FLAGS or re.search(LEAK,n))) and n not in DATES)

def describe(d,r):
    p=r['plan']; q=r['prompt'].lower()
    n=len(d);unit=r['unit'];notes=r['notes']
    r['findings']=[];r['charts']=[];r['facts']=[];r['recommendations']=[]
    f=r['findings']
    stat(r,unit.title(),f'{n:,}')
    status=p['status']
    outcome=None
    if status:
        states=status_values(d[status],status)
        counts=states.value_counts()
        r['status_counts']={str(k):int(v) for k,v in counts.items()}
        plot(r,'Subscription status',counts,'pie')
        known=states.isin(['Cancelled','Active','Not cancelled'])
        c=int(states.eq('Cancelled').sum()); den=int(known.sum())
        active=int(states.eq('Active').sum()); no=int(states.eq('Not cancelled').sum())
        if norm(status) in ('active','isactive','subscribed') or not states.eq('Cancelled').any() and states.isin(['Inactive','Paused','Expired','Suspended']).any():
            stat(r,'Active',f'{active:,}')
            f.append(f'{active:,} of {n:,} {unit} are marked active. Inactive or expired records do not establish cancellation.')
        elif den:
            rate=c/den
            stat(r,'Cancelled',f'{c:,}')
            stat(r,'Active' if not no else 'Not cancelled',f'{active+no:,}')
            stat(r,'Cancellation share',f'{rate:.1%}')
            f.append(f'{c:,} of {den:,} {unit} with a known outcome cancelled ({rate:.1%}). {active+no:,} are '+('marked active.' if not no else 'not marked as cancelled.'))
            if no: notes.append('A negative churn flag means no recorded cancellation. It does not confirm a paid, active subscription.')
            if den<n: notes.append(f'{n-den:,} other or unknown statuses are outside the cancellation denominator.')
            notes.append(f'Outcome field: {status}. This is the share in the selected data, not a monthly churn rate.')
            outcome=states.eq('Cancelled').astype(float).where(known)
            ci=stats.binomtest(c,den).proportion_ci(method='wilson')
            r['interval']=[float(ci.low),float(ci.high)]
            if unit!='rows': notes.append(f'95% Wilson interval for the share, assuming independent observations: {ci.low:.1%} to {ci.high:.1%}.')
            k=p['reason']
            if k and c:
                reasons=d.loc[states.eq('Cancelled'),k].dropna().astype(str)
                reasons=reasons[~reasons.str.lower().isin(['unknown','not specified','none','n/a','other/unknown','-','not applicable'])]
                if len(reasons):
                    counts=reasons.value_counts()
                    if len(counts)<=40 or counts.iloc[0]>1:
                        plot(r,'Reported reasons among cancellations',counts)
                        f.append(f'{len(reasons):,} of {c:,} cancellations have recorded reasons. The most frequent entry was "{clean_label(counts.index[0])}" ({counts.iloc[0]:,} of {len(reasons):,}).')
                        r['reason_top']=clean_label(counts.index[0])
                    else: notes.append('Reasons are mostly unique free text. No reliable recurring category was identified.')
            if not r.get('reason_top') and p['mode'] in ('diagnosis','prediction'):
                f.append('The data does not establish why individual customers left. No usable breakdown of reported reasons was found.')
        else: f.append(f'No recognized active or cancellation values in {status}. The original status distribution is in the profile.')
        if states.eq('Unknown').any(): notes.append(f"{int(states.eq('Unknown').sum()):,} unrecognized or missing statuses.")
    elif p['subscription']:
        f.append(f'The dataset covers {n:,} {unit}. It lacks a usable subscription outcome, so cancellation and active counts cannot be inferred.')
    k=p['target']
    if k and not status:
        s=d[k].dropna()
        if 0<len(s) and s.nunique()<=15:
            counts=s.value_counts()
            plot(r,k+' distribution',counts,'pie' if len(counts)<=6 else 'bar')
            f.append(f'{k} has {len(counts)} observed values. The most frequent is {clean_label(counts.index[0])} ({counts.iloc[0]:,} of {len(s):,}).')
            if len(counts)==2:
                level=counts.index[-1]
                outcome=d[k].eq(level).astype('Float64').where(d[k].notna()).astype(float)
                r['level']=str(level)
        elif pd.api.types.is_numeric_dtype(s) and len(s):
            outcome=d[k].astype(float)
            r['continuous']=True
    if p['id'] and unit=='rows':
        stat(r,'Distinct '+p['id'],f"{d[p['id']].nunique():,}")
    g=p['group'];m=p['measure'];op=p['agg']
    if g and d[g].nunique()>100 and not pd.api.types.is_numeric_dtype(d[g]):
        notes.append(f'{g} has too many groups for a readable chart.');g=None
    if g:
        groups=bucket(d[g]).fillna('Missing')
        counts=groups.value_counts()
        plot(r,f'{unit.title()} by {g}',counts,'pie' if len(counts)<=6 and 'pie' in q else 'bar')
        if status and outcome is not None:
            gb=outcome.groupby(groups).agg(['sum','count','mean']).sort_values('count',ascending=False)
            r['breakdown']=[{'Group':str(i),'Cancelled':int(row['sum']),'Known':int(row['count']),'Share (%)':round(row['mean']*100,2) if row['count'] else None} for i,row in gb.iterrows()]
            plot(r,'Cancellation share by '+g,gb['mean']*100,'bar','%')
            f.append('By '+g+' — '+', '.join(f"{v['Group']}: {v['Cancelled']}/{v['Known']} ({v['Share (%)']}%)" for v in r['breakdown'][:5] if v['Known'])+'.')
        elif not m:
            f.append('By '+g+' — '+', '.join(f'{clean_label(i)}: {v:,}' for i,v in counts.head(6).items())+'.')
    if m and op!='count' and d[m].notna().any():
        value=float(d[m].agg(op))
        stat(r,op.title()+' '+m,f'{value:,.2f}')
        f.append(f'{op.title()} {m} is {value:,.2f} across {d[m].count():,} recorded values.')
        if g:
            by=d[m].groupby(groups).agg(op).sort_values(ascending=False)
            plot(r,f'{op.title()} {m} by {g}',by,'bar',m)
            f.append('By '+g+' — '+', '.join(f'{clean_label(i)}: {v:,.2f}' for i,v in by.head(5).items())+'.')
    if p['date']:
        when=pd.to_datetime(d[p['date']],errors='coerce',utc=True)
        if when.notna().sum()>0:
            months=when.dt.strftime('%Y-%m')
            if months.nunique()>1:
                series=(d[m].groupby(months).agg(op) if m and op!='count' else months.value_counts().sort_index())
                plot(r,(op.title()+' '+m if m and op!='count' else 'Observations')+' by '+p['date'],series.tail(36),'line',m or 'count',36)
    if not f:
        f.append(f'There are {n:,} {unit} and {d.shape[1]:,} columns. {int(d.isna().sum().sum()):,} cells are missing.')
    if not r['charts']:
        for col in d:
            if not identifier(col) and 1<d[col].nunique()<=12:
                plot(r,col+' distribution',d[col].value_counts(),'pie' if d[col].nunique()<=5 else 'bar')
                break
    if len(r['charts'])<2:
        for col in ([m] if m else [])+list(d.select_dtypes('number')):
            if identifier(col) or d[col].nunique()<5: continue
            s=d[col].dropna()
            plot(r,col+' distribution',pd.cut(s.astype(float),8).value_counts(sort=False))
            f.append(f'{col} has a median of {s.median():,.2f}. The middle half falls between {s.quantile(.25):,.2f} and {s.quantile(.75):,.2f}.')
            break
    if not status and not p['subscription'] and ('how many' in q or 'count' in q):
        for col in d.columns:
            if identifier(col) or d[col].nunique()>15: continue
            levels=d[col].dropna().astype(str).value_counts()
            matched=[v for v in levels.index if len(v)>2 and re.search(r'\b'+re.escape(v.lower())+r'\b',q)]
            if matched:
                f.insert(0,'Across the selected '+unit+', '+', '.join(f'{v}: {levels[v]:,}' for v in matched)+f' ({col}).')
                break
    if 'missing' in q:
        missing=d.isna().sum().sort_values(ascending=False)
        f.insert(0,f'{int(missing.sum()):,} missing values across {int((missing>0).sum())} columns.')
        if missing.sum(): plot(r,'Missing values',missing[missing>0])
    return outcome

def statistics(d,r,y):
    p=r['plan']; a=r['associations']=[]
    if y is None or y.dropna().nunique()<2 or p['mode'] not in ('diagnosis','prediction'): return
    if p['subscription'] and r['unit']=='rows' and p['id'] and d[p['id']].duplicated().any():
        r['notes'].append('Repeated observations can bias comparisons. Provide one dated snapshot per customer for statistical tests.')
        return
    for k in d.columns[:100]:
        if not safe_feature(k,p) or norm(k).startswith('pixel') or d[k].nunique()<2: continue
        if not pd.api.types.is_numeric_dtype(d[k]) and d[k].nunique()>12: continue
        b=bucket(d[k])
        tmp=pd.DataFrame(dict(group=b,outcome=y)).dropna()
        if len(tmp)<20: continue
        t=tmp.groupby('group').outcome.agg(['size','mean'])
        t=t[t['size']>=max(5,len(tmp)*.025)]
        if len(t)<2: continue
        tmp=tmp[tmp.group.isin(t.index)]
        if tmp.outcome.nunique()<2: continue
        if r.get('continuous'):
            pv=stats.kruskal(*[x.outcome for _,x in tmp.groupby('group')]).pvalue
        else:
            tab=pd.crosstab(tmp.group,tmp.outcome).to_numpy()
            if tab.shape==(2,2): pv=stats.fisher_exact(tab).pvalue
            else:
                result=stats.chi2_contingency(tab)
                if result.expected_freq.min()<5: continue
                pv=result.pvalue
        if not np.isfinite(pv): continue
        hi=t['mean'].idxmax();lo=t['mean'].idxmin()
        a.append(dict(feature=k,high=str(hi),low=str(lo),high_n=int(t.loc[hi,'size']),low_n=int(t.loc[lo,'size']),
                      high_value=float(t.loc[hi,'mean']),low_value=float(t.loc[lo,'mean']),p=float(pv),
                      gap=float(t.loc[hi,'mean']-t.loc[lo,'mean'])))
    if a:
        for row,q in zip(a,stats.false_discovery_control([v['p'] for v in a])):
            row['adjusted_p']=float(q)
        a.sort(key=lambda v:(v['adjusted_p']>=.05,-v['gap']))
        reliable=[v for v in a if v['adjusted_p']<.05]
        unit='mean '+str(p['target']) if r.get('continuous') else ('cancellation share' if p['subscription'] else 'share of '+str(r.get('level')))
        fmt=lambda v:f'{v:,.2f}' if r.get('continuous') else f'{v:.1%}'
        for v in reliable[:3]:
            r['findings'].append(f"{v['feature']} — {unit} was {fmt(v['high_value'])} for {v['high']} (n={v['high_n']}) versus {fmt(v['low_value'])} for {v['low']} (n={v['low_n']}).")
        if reliable:
            plot(r,'Largest observed group differences',pd.Series({v['feature']:v['gap']*(1 if r.get('continuous') else 100) for v in reliable[:6]}),'bar','units' if r.get('continuous') else 'percentage points')
        else: r['findings'].append('No tested group difference passed the adjusted 5% threshold.')
        r['notes'].append('Exploratory associations only. Numeric fields use quartiles where possible. Small groups are excluded. Tests compare whole fields with Benjamini-Hochberg adjustment. Group differences do not prove causation.')
    else: r['notes'].append('Too little comparable evidence for reliable group tests.')

def recommend(r):
    p=r['plan'];tips=r['recommendations']
    if r.get('reason_top'): tips.append('Review the reported issue "'+r['reason_top']+'" with customers and test a targeted change against a control group.')
    if p['subscription']:
        if not p['status']: tips.append('Collect one status per customer and observation date, with a cancellation indicator and reason.')
        elif not r.get('reason_top'): tips.append('Capture a voluntary cancellation reason and timestamp before attributing churn to a specific factor.')
        if r.get('associations') and r['associations'][0]['adjusted_p']<.05:
            v=r['associations'][0]
            tips.append(f"Investigate the higher-share group in {v['feature']} ({v['high']}). Randomize an appropriate retention intervention and compare next-period cancellation shares with a control.")
    if r.get('scores'):
        tips.append('Check the model on a newer independent sample before relying on its predictions. Review the highest-impact fields for information unavailable at prediction time.')
    if r.get('missing') and not r.get('reason_top'): tips.append('Inspect the missing fields in the data profile before interpreting group differences.')
    if not tips: tips.append('Repeat this comparison on a second sample to check whether the same pattern holds.')
