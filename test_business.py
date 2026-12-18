import pandas as pd
import numpy as np
import json
from engine import run,drift

from demo import sample

def ask(d,q,path):
    return run(d,'Auto',None,q,path)

def test_churn(tmp_path):
    d=sample()
    r=ask(d,'Why are customers cancelling their subscription? How many cancelled by plan? Show a pie chart.',tmp_path)
    assert r['task']=='EDA' and r['status_counts']['Cancelled']==int(d.churn.sum())
    assert r['reason_top']=='Payment failure' and r['breakdown'] and r['charts'][0]['kind']=='pie'
    assert r['associations'][0]['feature']=='plan'
    assert not (tmp_path/'model.json').exists()
    assert (tmp_path/'report.pdf').read_bytes().startswith(b'%PDF')

def test_train(tmp_path):
    d=sample()
    d.loc[:9,'churn']=np.nan
    r=ask(d,'How many cancelled, why and predict customer churn',tmp_path)
    assert r['task']=='Classification' and r['test_rows']>0
    m=json.loads((tmp_path/'model.json').read_text())
    from engine import predict
    assert len(r['tuning'])==3
    assert len(predict(d.head(),m))==5
    assert 'cancellation_reason' not in m['schema'] and 'customer_id' not in m['schema']
    assert (pd.read_csv(tmp_path/'predictions.csv').split=='new').sum()==10

def test_people(tmp_path):
    d=pd.DataFrame(dict(customer_id=[1,1,2,3,4],date=['2024-02-01','2024-01-01','2024-01-02','2024-01-03','2024-01-04'],subscription_status=['Cancelled','Active','Active',None,'Paused']))
    r=ask(d,'how many active subscriptions and cancelled?',tmp_path)
    assert r['retained']==4 and r['status_counts']==dict(Cancelled=1,Active=1,Unknown=1,Paused=1)

def test_sales(tmp_path):
    d=pd.DataFrame({'region':['South','South','West'],'sales':[20,20,50]})
    r=ask(d,'Total sales by region',tmp_path)
    assert r['charts'][1]['values']==[50.,40.]
    assert '90.00' in r['findings'][0]

def test_absent(tmp_path):
    r=ask(pd.DataFrame(dict(plan=['A','B','B'])),'Why are customers cancelling?',tmp_path)
    assert not r['scores'] and 'cannot be inferred' in r['findings'][0]

def test_filter(tmp_path):
    r=ask(sample(),'How many customers with watch hours below 10 cancelled?',tmp_path)
    assert r['retained']==int((sample().watch_hours<10).sum())

def test_continuous(tmp_path):
    d=sample()
    r=ask(d,'Estimate monthly fee',tmp_path)
    assert r['task']=='Regression' and r.get('test') is not None
