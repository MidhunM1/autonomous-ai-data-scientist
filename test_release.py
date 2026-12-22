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
    monkeypatch.setattr(intake,'gemini',fail)
    monkeypatch.setattr(providers,'groq_json',lambda prompt,key,role:{'target':'label'})
    ans,who=Connection('test','test',True).ask('plan')
    assert who=='Groq' and ans['target']=='label'

def test_hosted_keys_restricted_to_verified_owner(monkeypatch):
    from providers import session_keys,connection
    monkeypatch.setenv('PUBLIC_DEMO','1')
    monkeypatch.setenv('MANAGED_PROVIDER_OWNER_ID','owner-account')
    monkeypatch.setenv('GEMINI_API_KEY','host-gemini')
    monkeypatch.setenv('GROQ_API_KEY','host-groq')
    assert session_keys(None)==('','')
    assert session_keys('other-account')==('','')
    assert not connection(*session_keys('other-account')).available()
    assert session_keys('owner-account')==('host-gemini','host-groq')
    assert session_keys('owner-account','own-key')==('own-key','host-groq')
    assert session_keys('other-account','personal-key')==('personal-key','')
    assert 'host-gemini' not in repr(connection(*session_keys('owner-account')))
    monkeypatch.setenv('PUBLIC_DEMO','0')
    assert session_keys('owner-account')==('','')
    assert connection().available()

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
