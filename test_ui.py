from streamlit.testing.v1 import AppTest
from pathlib import Path
import shutil
def test_ui(tmp_path,monkeypatch):
    for name in ['app.py','requirements.txt','engine.py','report.py','intake.py','demo.py','api.py','questions.py','evidence.py','dashboard.py','cloud_auth.py','cloud_store.py','jobs.py','providers.py','special.py']:
        shutil.copy(name,tmp_path/name)
    monkeypatch.chdir(tmp_path)
    t=AppTest.from_file('app.py',default_timeout=60).run()
    t.radio[0].set_value('Create account')
    t.text_input[0].input('demo')
    t.text_input[1].input('example-pass')
    t.button[0].click().run()
    t.text_input[0].input('Trial')
    def click(label):
        next(b for b in t.button if b.label==label).click().run()
        assert not t.exception and not t.error, [e.value for e in t.error]
    click('Create project')
    import pandas as pd
    path=next(Path('private').glob('*/*/title')).parent
    pd.DataFrame({'x':range(100),'label':[i>50 for i in range(100)]}).to_csv(path/'current.csv',index=False)
    t.text_area[0].input('Train a model')
    click('Analyze and show results')
    assert t.metric and not t.error
    assert len(t.get('download_button'))>=3
    t.radio[0].set_value('Predict').run()
    click('Predict')

    t.radio[0].set_value('History').run()
    assert t.metric and not t.exception and not t.error
    t.radio[0].set_value('Analyze').run()
    t.text_area[0].input('How many rows are in the data?')
    click('Analyze and show results')
    assert t.metric[0].value=='100'

    t.text_input[[w.label for w in t.text_input].index('New project')].input('Subscriptions')
    click('Create project')
    click('Load synthetic subscription example')
    click('Analyze and show results')
    assert any(m.value=='161' for m in t.metric)
    assert len(t.get('plotly_chart'))>=3
    assert len(t.get('download_button'))>=3
