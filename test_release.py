import json,time
import pandas as pd
import numpy as np
from engine import run
from jobs import submit,status
from providers import Connection
import urllib.error

def test_anomaly(tmp_path):
    d=pd.DataFrame({'measurement':np.r_[np.arange(99)/100,999.]})
    r=run(d,'Auto',None,'Detect unusual records and anomalies',tmp_path)
    assert r['task']=='Anomaly detection'
    a=pd.read_csv(tmp_path/'anomalies.csv')
    assert bool(a.iloc[-1].is_anomaly) and a.is_anomaly.sum()>0

def test_forecast(tmp_path):
    d=pd.DataFrame({'date':pd.date_range('2024-01-01',periods=24,freq='MS'),'sales':np.arange(24)*2+10.})
    r=run(d,'Auto',None,'Forecast sales by month',tmp_path)
    assert r['task']=='Forecast'
    f=pd.read_csv(tmp_path/'forecast.csv')
    assert np.allclose(f.forecast,[58,60,62])

def test_fallback(monkeypatch):
    import intake,providers
    def fail(*a,**k):raise TimeoutError()
    class Response:
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self):return json.dumps({'choices':[{'message':{'content':json.dumps({'target':'label'})}}]}).encode()
    monkeypatch.setattr(intake,'gemini',fail)
    monkeypatch.setattr(providers.urllib.request,'urlopen',lambda *a,**k:Response())
    ans,who=Connection('test','test',True).ask('plan')
    assert who=='Groq' and ans['target']=='label'

def test_job(tmp_path):
    import threading
    ready=threading.Event()
    release=threading.Event()
    def task(progress):
        progress('step one')
        ready.set()
        release.wait(5)
        progress('step two')
    j=submit(tmp_path,task)
    assert ready.wait(5)
    j.cancel()
    release.set()
    for _ in range(100):
        if status(tmp_path)['state']=='cancelled':break
        time.sleep(.03)
    assert status(tmp_path)['state']=='cancelled'
