from engine import *
import tempfile

def test_runs():
    rng=np.random.default_rng(1)
    x=rng.normal(size=75000)
    for t in ['Classification','Regression','Clustering','EDA']:
        d=pd.DataFrame(dict(value=x,region=rng.choice(['East','West'],len(x))))
        target=None
        if t in ('Classification','Regression'):
            target='result'
            d[target]=x>0 if t=='Classification' else 3*x
        with tempfile.TemporaryDirectory(dir='.') as p:
            r=run(d,t,target,'',p)
            print(t,r.get('winner'),r.get('test'))
            if t!='EDA':
                assert len(predict(d.head(),json.loads((Path(p)/'model.json').read_text())))==5
            if t=='Classification': assert r['test']>.95
            if t=='Regression': assert r['test']>-.1
if __name__=='__main__': test_runs()
