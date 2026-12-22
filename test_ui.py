import os,time
from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

def test_chat_ui(tmp_path,monkeypatch):
    monkeypatch.setenv('DATA_ROOT',str(tmp_path/'private'))
    monkeypatch.delenv('PUBLIC_DEMO',raising=False)
    monkeypatch.delenv('SUPABASE_URL',raising=False)
    monkeypatch.delenv('SUPABASE_PUBLISHABLE_KEY',raising=False)
    monkeypatch.delenv('SUPABASE_ANON_KEY',raising=False)
    import cloud_auth
    monkeypatch.setattr(cloud_auth,'enabled',lambda:False)
    t=AppTest.from_file('app.py',default_timeout=60).run()
    assert not t.exception
    assert any(b.label=='Forgot password?' for b in t.button)
    def click(label):
        next(b for b in t.button if b.label==label).click().run()
        assert not t.exception and not t.error,[e.value for e in t.error]
    click('Create account')
    next(w for w in t.text_input if w.label=='Email address').input('demo@example.com')
    next(w for w in t.text_input if w.label=='Password').input('example-pass')
    click('Create account')
    assert any(b.label=='＋ New chat' for b in t.button)
    assert len(t.chat_input)==1
    t.selectbox[0].set_value('Local analysis').run()
    click('Churn causes')
    def finish():
        for _ in range(160):
            time.sleep(.15)
            t.run()
            assert not t.exception,[e.value for e in t.exception]
            if t.metric and len(t.get('download_button'))>=2:return
        raise AssertionError([e.value for e in t.error])
    finish()
    assert any(m.value=='161' for m in t.metric)
    assert len(t.get('plotly_chart'))>=2
    assert len(t.get('download_button'))>=2
    assert all('agent activity' not in e.label.lower() for e in t.expander)
    click('＋ New chat')
    assert not t.metric
    assert len(t.chat_input)==1
    assert len(list((tmp_path/'private').glob('*/*/title')))==2

def test_provider_selection(monkeypatch):
    from providers import connection
    monkeypatch.delenv('PUBLIC_DEMO',raising=False)
    monkeypatch.setenv('GEMINI_API_KEY','example')
    monkeypatch.setenv('GROQ_API_KEY','example')
    assert connection(planning=True,provider='Gemini').gemini
    assert not connection(planning=True,provider='Gemini').groq
    assert connection(planning=True,provider='Groq').groq
    assert not connection(planning=True,provider='Groq').gemini
    assert not connection(planning=False,provider='Local analysis').available()
def test_selected_provider_receives_schema_and_evidence(tmp_path,monkeypatch):
    from engine import run
    import providers
    calls=[]
    def ask(self,prompt,role='Planner'):
        assert self.groq=='test-groq' and self.gemini==''
        calls.append((role,prompt))
        if role=='Planner':
            return {'mode':'summary','target':None,'group':None,'measure':'revenue','agg':'sum','subscription':False,'status':None,'reason':None},'Groq'
        return {'interpretation':'The result summarizes the supplied revenue data.','checks':[]},'Groq'
    monkeypatch.setattr(providers.Connection,'ask',ask)
    d=pd.DataFrame({'revenue':[2.,3.,4.],'region':['A','B','C']})
    r=run(d,'Auto',None,'What is total revenue?',tmp_path,key='test-gemini',
        groq='test-groq',planning=True,provider='Groq')
    assert r['plan']['provider'].startswith('Groq')
    assert r['ai_review']['provider']=='Groq'
    assert [role for role,_ in calls]==['Planner','Evidence reviewer']
    assert 'Missing data analysis' in r['agents']
