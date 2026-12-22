import json, sys, re
from pathlib import Path
from questions import decide, tidy, scope, status_values
from evidence import describe, statistics, recommend, safe_feature, plot
import shutil
import base64
from functools import lru_cache

@lru_cache(maxsize=3)
def booster(raw):
    import xgboost as xgb
    model=xgb.Booster()
    model.load_model(bytearray(base64.b64decode(raw)))
    model.set_param({'nthread':2})
    return model

import pandas as pd
import numpy as np
from langgraph.graph import StateGraph, START, END

def encode(x, m, fit=False):
    parts=[]
    if fit:
        m['schema']={}
        for k,s in x.items():
            if s.nunique()<2 or re.search(r'(^id$|_id$)',k,re.I): continue
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                spec=[float(s.median()),float(s.std() or 1)]
            elif s.nunique()<=100:
                spec=s.dropna().astype(str).value_counts().head(12).index.tolist()
            else: continue
            m['schema'][k]=spec
    for k,v in m['schema'].items():
        if isinstance(v[0],str):
            parts.extend([(x[k].astype(str)==a).to_numpy(float) for a in v])
        else:
            parts.append(((pd.to_numeric(x[k],errors='coerce').astype(float).fillna(v[0])-v[0])/v[1]).to_numpy(float).clip(-10,10))
    if not 0<len(parts)<=200: raise ValueError('Choose between 1 and 200 encoded features')
    return np.column_stack(parts)

def design(x,m):
    if 'projection' in m:
        x=np.column_stack([x,np.tanh(x@np.array(m['projection'])+m['bias'])])
    return np.column_stack([np.ones(len(x)),x])

def distances(x,c):
    return (x*x).sum(1)[:,None]+(c*c).sum(1)-2*x@c.T

def predict(df,m):
    x=encode(df,m)
    if 'booster' in m:
        raw=booster(m['booster']).inplace_predict(x)
        if 'classes' not in m: return raw
        return np.array(m['classes'])[(raw>=.5).astype(int) if raw.ndim==1 else raw.argmax(1)]
    if 'trees' in m:
        votes=0
        for tree in m['trees']:
            left,right,feature,threshold,value=map(np.asarray,tree)
            ids=np.zeros(len(x),dtype=int)
            for _ in range(12):
                ids=np.where(left[ids]<0,ids,np.where(x[np.arange(len(x)),feature[ids].clip(0)]<=threshold[ids],left[ids],right[ids]))
            votes=votes+value[ids]
        return np.array(m['classes'])[(votes/len(m['trees'])).argmax(1)] if 'classes' in m else votes[:,0]/len(m['trees'])
    if 'centers' in m: return distances(x,np.array(m['centers'])).argmin(1)
    p=design(x,m)@np.array(m['weights'])
    return np.array(m['classes'])[p.argmax(1)] if 'classes' in m else p

def run(df,task,target,prompt,out,log=print,key=None,planning=None,prior=None,resolved=None,groq=None,provider=None):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(42)
    r=dict(task=task,target=target,prompt=prompt,rows=len(df),scores={},agents=[],notes=[])
    scoped=outcome=unknown=None
    from providers import connection
    ai=connection(key,groq,planning,provider=provider)
    def collect():
        if df.empty or not df.columns.is_unique: raise ValueError("Provide a table with unique column names and at least one row.")
        if len(df.columns)>500 or df.size>3000000 or len(df)>100000: raise ValueError('This build accepts up to 100,000 rows, 500 columns and 3 million cells.')
        r['columns']=len(df.columns)
        df.to_csv(out/'input.csv',index=False)
    def manager():
        nonlocal task,target
        p=resolved or decide(df,prompt,key,planning,prior,groq,provider=provider)
        if not resolved and task!='Auto':
            p.update(task=task,target=target,mode='prediction' if target else 'summary')
        task,target=p['task'],p['target']
        r['plan']=p
        r['notes'].extend(p['notes'])
        r.update(task=task,target=target)
        log(f"{p['provider']} | {p['mode']} | {target or 'descriptive analysis'}")
    def analysis():
        r.update(missing=int(df.isna().sum().sum()),duplicates=int(df.duplicated().sum()))
        profile=df.describe(include='all').T
        profile['missing_cells']=df.isna().sum()
        profile['distinct_values']=df.nunique()
        profile.to_csv(out/'profile.csv')
    def missing_analysis():
        r['missing_by_column']={str(k):int(v) for k,v in df.isna().sum().items() if v}
    def clean():
        nonlocal df,scoped
        df=tidy(df)
        scoped,r['unit']=scope(df,r['plan'],prompt,r['notes'])
        if scoped.empty: raise ValueError('No records matched the question.')
        scoped.to_csv(out/'clean.csv',index=False)
        r['retained']=len(scoped)
        if r['duplicates']: r['notes'].append(f"{r['duplicates']:,} exact duplicate rows in the input. Repeated observations are preserved for counts unless duplicate customer IDs are resolved. Training excludes exact duplicates.")
    def explore():
        nonlocal outcome
        scoped.select_dtypes('number').iloc[:,:80].corr().to_csv(out/'correlation.csv')
        outcome=describe(scoped,r)
        if 'breakdown' in r: pd.DataFrame(r['breakdown']).to_csv(out/'breakdown.csv',index=False)
    def tests():
        statistics(scoped,r,outcome)
        if r['associations']: pd.DataFrame(r['associations']).to_csv(out/'statistics.csv',index=False)
    m={}
    def features():
        nonlocal train,val,test,x,y,df,unknown
        df=scoped.drop_duplicates().reset_index(drop=True)
        p=r['plan']
        if p['subscription'] and p['id'] and df[p['id']].duplicated().any():
            raise ValueError('Duplicate customer IDs need unambiguous observation dates for model training.')
        if target:
            if p['subscription'] and outcome is not None:
                observed=df[target].notna()
                recognized=status_values(df[target],target).isin(['Cancelled','Active','Not cancelled'])
                df=df[~observed | recognized].copy()
                df[target]=status_values(df[target],target).map({'Cancelled':'Cancelled','Active':'Not cancelled','Not cancelled':'Not cancelled'})
            unknown=df[df[target].isna()].copy()
            df=df.dropna(subset=[target]).reset_index(drop=True)
            if df[target].nunique()<2: raise ValueError('Training needs at least two different outcomes.')
        if len(df)<30: raise ValueError('Training needs 30 distinct labelled observations or 30 rows for clustering.')
        from sklearn.model_selection import train_test_split
        strat=df[target].astype(str) if task=='Classification' else None
        if strat is not None and (strat.value_counts().min()<5 or strat.nunique()>50):
            raise ValueError('Training needs at least five records per class and at most 50 classes.')
        train,rest=train_test_split(np.arange(len(df)),test_size=.4,random_state=42,stratify=strat)
        val,test=train_test_split(rest,test_size=.5,random_state=43,stratify=strat.iloc[rest] if strat is not None else None)
        data=df[[k for k in df if safe_feature(k,p) and (not target or not df[k].equals(df[target]))]]
        x=encode(data.iloc[train],m,True)
        r['excluded']=[k for k in scoped if k!=target and k not in m['schema']]
        if r['excluded']: r['notes'].append('Excluded identifiers, possible leakage or unsuitable fields: '+', '.join(r['excluded'][:15]))
        if task=='Classification':
            classes,y=np.unique(df[target].astype(str).to_numpy()[train],return_inverse=True)
            if not 2<=len(classes)<=50 or len(classes)!=df[target].nunique(): raise ValueError('Need 2–50 classes represented in training')
            m['classes']=classes.tolist()
            y=np.eye(len(classes))[y]
        elif target: y=df[target].to_numpy(float)[train]
    train=val=test=x=y=None
    candidates={}
    def boosted(depth,eta,rounds):
        import xgboost as xgb
        cls=len(m.get('classes',[]))
        params=dict(max_depth=depth,eta=eta,seed=42,nthread=2,tree_method='hist',
                    objective='binary:logistic' if cls==2 else 'multi:softprob' if cls else 'reg:squarederror')
        if cls>2: params['num_class']=cls
        dm=xgb.DMatrix(x,label=y.argmax(1) if cls else y,nthread=2)
        model=xgb.train(params,dm,num_boost_round=rounds)
        return dict(m,booster=base64.b64encode(model.save_raw(raw_format='ubj')).decode(),settings=dict(params,rounds=rounds))
    def training():
        if not target:
            for k in range(2,6):
                c=x[rng.choice(len(x),k,replace=False)]
                for _ in range(20):
                    a=distances(x,c).argmin(1)
                    c=np.array([x[a==i].mean(0) if (a==i).any() else c[i] for i in range(k)])
                candidates[f'KMeans {k}']=dict(m,centers=c.tolist())
            return
        from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
        forest=(ExtraTreesClassifier if 'classes' in m else ExtraTreesRegressor)(n_estimators=24,max_depth=12,min_samples_leaf=2,random_state=42)
        forest.fit(x,y.argmax(1) if 'classes' in m else y)
        trees=[]
        for est in forest.estimators_:
            t=est.tree_
            trees.append([a.tolist() for a in (t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,:])])
        candidates['Extra Trees']=dict(m,trees=trees)
        if len(m.get('classes',[]))<=10 and len(x)*x.shape[1]<=5000000:
            try:
                candidates['XGBoost']=boosted(4,.1,40)
            except (ImportError,ValueError,RuntimeError,OSError) as exc:
                r['notes'].append(f'Boosted trees unavailable ({type(exc).__name__}). Other candidates still evaluated.')
        for name in ['Mean baseline','Ridge','Random features']:
            model=m.copy()
            if name=='Random features':
                model.update(projection=rng.normal(size=(x.shape[1],48)).tolist(),bias=rng.normal(size=48).tolist())
            fit(name,model,1)
    def fit(name,model,alpha):
        z=design(x,model)
        w=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@y)
        if name=='Mean baseline': w[:]=0; w[0]=y.mean(0)
        candidates[name]=dict(model,weights=w.tolist(),alpha=alpha)
    def score(d,model):
        if not target:
            a=np.sqrt(distances(encode(d,model),np.array(model['centers'])).clip(0)).round(8)
            b=np.sort(a,axis=1)
            return float(np.mean(1-b[:,0]/(b[:,1]+1e-10))) if len(np.unique(a.argmin(1)))==a.shape[1] else 0.
        p=predict(d,model)
        if 'classes' in model: return float(np.mean(p==d[target].astype(str).to_numpy()))
        return -float(np.sqrt(np.mean((p-d[target].to_numpy(float))**2)))
    def evaluate():
        r['metric']='Accuracy' if 'classes' in m else 'Negative RMSE' if target else 'Relative centroid separation'
        r['scores']={n:score(df.iloc[val],model) for n,model in candidates.items()}
        r['winner']=max(r['scores'],key=r['scores'].get)
    def optimise():
        if target:
            for n in ['Ridge','Random features']:
                for a in [.01,100]: fit(f'{n} ({a})',candidates[n],a)
            if 'XGBoost' in candidates:
                try:
                    import optuna
                    optuna.logging.set_verbosity(optuna.logging.WARNING)
                    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42))
                    def trial_score(trial):
                        candidate=boosted(trial.suggest_int('depth',2,6),trial.suggest_float('eta',.04,.25),trial.suggest_int('rounds',25,65))
                        name=f'Boost trial {trial.number+1}'
                        candidates[name]=candidate
                        return score(df.iloc[val],candidate)
                    study.optimize(trial_score,n_trials=3)
                    r['tuning']=[dict(params=t.params,score=t.value) for t in study.trials]
                except (ImportError,RuntimeError,ValueError,OSError) as exc:
                    r['notes'].append(f'Optional tuning unavailable ({type(exc).__name__}). Kept the baseline search.')
            evaluate()
    def cv():
        if not target or task not in ('Classification','Regression'): return
        from sklearn.model_selection import StratifiedKFold, KFold
        eligible=df.iloc[np.concatenate([train,val])].reset_index(drop=True)
        if len(eligible)>15000: eligible=eligible.sample(15000,random_state=42)
        labels=eligible[target].astype(str) if task=='Classification' else eligible[target].astype(float)
        split=StratifiedKFold(n_splits=3,shuffle=True,random_state=42) if task=='Classification' else KFold(n_splits=3,shuffle=True,random_state=42)
        if task=='Classification' and labels.value_counts().min()<3: return
        vals=[]
        for tr,te in split.split(eligible,labels):
            base={}
            fields=list(m['schema'])
            xx=encode(eligible.iloc[tr][fields],base,True)
            zz=encode(eligible.iloc[te][fields],base)
            if task=='Classification':
                cls,yi=np.unique(labels.iloc[tr],return_inverse=True)
                yt=np.eye(len(cls))[yi]
            else: yt=labels.iloc[tr].to_numpy()
            u=design(xx,base); v=design(zz,base)
            w=np.linalg.solve(u.T@u+np.eye(u.shape[1]),u.T@yt)
            pred=v@w
            vals.append(float(np.mean(cls[pred.argmax(1)]==labels.iloc[te].to_numpy())) if task=='Classification' else -float(np.sqrt(np.mean((pred-labels.iloc[te])**2))))
        r['cross_validation']={'model':'Ridge benchmark','scores':vals,'mean':float(np.mean(vals)),'metric':r['metric']}
        r['notes'].append(f"Three-fold ridge benchmark on development rows only: {np.mean(vals):.4g} {r['metric']}. Final test rows excluded.")
    def special_analysis():
        if task in ('Forecast','Anomaly detection'):
            from special import run_special
            run_special(scoped,r,out)
    def interpretation():
        if not planning or not ai.available():return
        try:
            # Only offer the computed facts, not the raw dataset. Free-text values may contain private info.
            facts={'task':task,'facts':r.get('facts',[]),'findings':r.get('findings',[]),'notes':r['notes']}
            review,provider=ai.ask('Review only this computed evidence. Return JSON with keys interpretation (short text) and checks (list of up to 3 short caveats). Do not introduce numbers, claims of cause, or facts beyond evidence. '+json.dumps(facts)[:10000],role='Evidence reviewer')
            if isinstance(review,dict) and isinstance(review.get('interpretation'),str):
                r['ai_review']={'provider':provider,'interpretation':review['interpretation'][:1500],'checks':[str(v)[:300] for v in review.get('checks',[])[:3]] if isinstance(review.get('checks'),list) else []}
        except Exception:
            r['notes'].append('Optional LLM evidence review unavailable; deterministic calculations remain.')
    def explain():
        if task in ('Classification','Regression','Clustering'):
            best=candidates[r['winner']]
            (out/'model.json').write_text(json.dumps(best,allow_nan=False))
            r['test_rows']=len(test)
            r['test']=score(df.iloc[test],best)
            sample=df.iloc[val[:min(1000,len(val))]].copy()
            if len(best['schema'])>60: r['notes'].append('Permutation importance covers the first 60 input fields.')
            if 'booster' in best and len(best.get('classes',[]))<=2:
                import xgboost as xgb
                contributions=booster(best['booster']).predict(xgb.DMatrix(encode(sample,best),nthread=2),pred_contribs=True)
                values=np.abs(contributions[:,:-1]).mean(axis=0)
                start=0
                r['shap']={}
                for k,v in best['schema'].items():
                    width=len(v) if isinstance(v[0],str) else 1
                    r['shap'][k]=float(values[start:start+width].sum())
                    start+=width
                plot(r,'Tree SHAP | mean absolute contributions',pd.Series(r['shap']).sort_values(ascending=False).head(8),'bar','raw score')
            base=score(sample,best)
            r['importance']={}
            for k in list(best['schema'])[:60]:
                shuffled=sample.copy()
                shuffled[k]=rng.permutation(sample[k].values)
                r['importance'][k]=base-score(shuffled,best)
            output=df.copy()
            output['prediction']=predict(df,best)
            output['split']='training'
            output.loc[df.index[val],'split']='validation'
            output.loc[df.index[test],'split']='held-out test'
            if unknown is not None and len(unknown):
                unknown['prediction']=predict(unknown,best)
                unknown['split']='new'
                output=pd.concat([unknown,output],ignore_index=True)
            output.to_csv(out/'predictions.csv',index=False)
            if not target: df.assign(cluster=predict(df,best)).to_csv(out/'segments.csv',index=False)
            if task=='Classification':
                from sklearn.metrics import classification_report,confusion_matrix
                actual=df.iloc[test][target].astype(str)
                estimated=predict(df.iloc[test],best)
                r['class_metrics']=classification_report(actual,estimated,output_dict=True,zero_division=0)
                pd.DataFrame(confusion_matrix(actual,estimated,labels=best['classes']),index=best['classes'],columns=best['classes']).to_csv(out/'confusion.csv')
                r['findings'].append(f"{r['winner']} correctly classified {r['test']:.1%} of {len(test):,} held-out rows. Macro F1 was {r['class_metrics']['macro avg']['f1-score']:.3f}.")
            elif task=='Regression':
                mae=np.mean(abs(df.iloc[test][target].to_numpy(float)-predict(df.iloc[test],best)))
                r['findings'].append(f"{r['winner']} had mean absolute error {mae:,.3f} and RMSE {-r['test']:,.3f} on {len(test):,} held-out rows.")
            else:
                plot(r,'Segment membership',output.prediction.value_counts(),'pie')
                r['findings'].append(f"{r['winner']} had the best validation separation. Cluster IDs are arbitrary.")
            k=max(r['importance'],key=r['importance'].get)
            if r['importance'][k]>0:
                r['findings'].append(f"Shuffling {k} reduced the validation sample score most ({r['importance'][k]:.4g}). This indicates model reliance, not causality.")
            r['notes'].append('Predictions are for the observed outcome. Training rows are in-sample. Only held-out test rows count toward the final score.')
    def deployment():
        for filename in ('engine.py','api.py','questions.py','evidence.py','intake.py','report.py','requirements.txt','providers.py','special.py'):
            shutil.copyfile(Path(__file__).with_name(filename),out/filename)
        (out/'config.json').write_text(json.dumps(dict(task=task,target=target,prompt=prompt,resolved=r['plan'])))
        (out/'RUN.txt').write_text('Install requirements and run python engine.py to reproduce this analysis from input.csv. If model.json exists run python -m uvicorn api:app --host 127.0.0.1 locally. POST a JSON array of feature objects to /predict. Never publish raw records or expose this unauthenticated endpoint.')
    def monitor():
        reference={}
        for k,v in m['schema'].items():
            s=df.iloc[train][k]
            reference[k]=dict(levels=s.dropna().astype(str).value_counts().head(50).index.tolist()) if isinstance(v[0],str) else dict(mean=float(s.mean()),sd=float(s.std()))
        (out/'reference.json').write_text(json.dumps(reference))
        if unknown is not None and len(unknown)>=10:
            r['drift']=drift(unknown,reference)
    def report():
        from report import pdf
        (out/'report.pdf').write_bytes(pdf(r))
        (out/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False))
    stages=[
        ('Data collection',collect),('Problem understanding',manager),('Data profiling',analysis),
        ('Missing data analysis',missing_analysis),('Cleaning and preprocessing',clean),('Exploratory analysis',explore),('Statistical analysis',tests),
        ('Solution selection',lambda:log(task if task!='EDA' else 'Use observed data')),
        ('Feature engineering',features),('Training',training),('Evaluation',evaluate),('Optimisation',optimise),('Cross-validation benchmark',cv),('Specialised analysis',special_analysis),
        ('Explainability and predictions',explain),('Recommendations',lambda:recommend(r)),('AI evidence review',interpretation),
        ('Deployment package',deployment),('Monitoring baseline',monitor),('Report',report)]
    graph=StateGraph(dict)
    prev=START
    for name,fn in stages:
        def node(state,label=name,action=fn):
            if action in (features,training,evaluate,optimise,explain,monitor,cv) and task not in ('Classification','Regression','Clustering'):
                return {'stage':label}
            log(label)
            r['agents'].append(label)
            try:
                action()
            except ValueError as exc:
                if action not in (features,cv,special_analysis): raise
                r['notes'].append('Model skipped. '+str(exc))
                r['findings'].append('Only observed results are available. '+str(exc))
                if action!=cv: skip_model()
            return {'stage':label}
        graph.add_node(name,node)
        graph.add_edge(prev,name)
        prev=name
    def skip_model():
        nonlocal task
        task='EDA'
        r['task']=task
    graph.add_edge(prev,END)
    graph.compile().invoke({'stage':'start'},config={'recursion_limit':50})
    return r

def drift(batch,reference):
    alerts=[]
    for k,ref in reference.items():
        if k not in batch: alerts.append(f'Missing input {k}');continue
        if 'levels' in ref:
            share=(~batch[k].astype(str).isin(ref['levels'])).mean()
            if share>.1: alerts.append(f'{k}: {share:.0%} outside the reference categories.')
        else:
            mean=pd.to_numeric(batch[k],errors='coerce').mean()
            if abs(mean-ref['mean'])>ref['sd']*.5: alerts.append(f'{k}: mean shifted by over half a training standard deviation.')
    return alerts

if __name__=='__main__':
    config=json.loads(Path('config.json').read_text())
    run(pd.read_csv('input.csv'),out='replay',**config)
