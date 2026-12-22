import io,json,zipfile
from pathlib import Path
from uuid import uuid4
import pytest
from cloud_store import Store,CloudError,pack_run,unpack_run
def session():
    return {'user':{'id':str(uuid4())},'access_token':'test','refresh_token':'refresh','expires_in':3600}
def test_archive_round_trip(tmp_path):
    a=tmp_path/'20261222-123456-123456';a.mkdir()
    (a/'results.json').write_text(json.dumps({'prompt':'Predict churn','plan':{'target':'churn'}}))
    (a/'predictions.csv').write_text('prediction\n1\n')
    (a/'input.csv').write_text('label\n1\n')
    (a/'secret.env').write_text('never copy')
    out=tmp_path/'restore'/a.name
    unpack_run(pack_run(a),out)
    assert (out/'predictions.csv').read_text()=='prediction\n1\n'
    assert json.loads((out/'results.json').read_text())['plan']['target']=='churn'
    assert not (out/'secret.env').exists()
def test_zip_path_traversal(tmp_path):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w') as z:
        z.writestr('../evil','bad');z.writestr('results.json','{"prompt":"x"}')
    with pytest.raises(CloudError):unpack_run(b.getvalue(),tmp_path/'20261222-123456-123456')
def test_user_isolation_and_cloud_restore(tmp_path,monkeypatch):
    objects={}
    def request(self,path,method='GET',data=None,content='application/json',extra=None):
        if path.startswith('object/list/'):
            prefix=json.loads(data)['prefix']+'/'
            names=sorted({k.removeprefix(prefix).split('/')[0] for k in objects if k.startswith(prefix)})
            return json.dumps([{'name':n} for n in names]).encode()
        if method=='POST':
            key=path.split('/',2)[2]
            assert key.startswith(self.uid+'/')
            objects[key]=data;return b'{}'
        if method=='GET':
            key=path.split('/',3)[3]
            assert key.startswith(self.uid+'/')
            return objects[key]
        if method=='DELETE':
            for key in json.loads(data)['prefixes']:
                assert key.startswith(self.uid+'/')
                objects.pop(key,None)
            return b'{}'
        raise AssertionError(path)
    monkeypatch.setattr(Store,'_request',request)
    s1,s2=Store(session()),Store(session())
    p=tmp_path/'1234567890abcdef';p.mkdir()
    (p/'title').write_text('Trial')
    (p/'current.csv').write_text('x,y\n1,2\n')
    a=p/'20261222-123456-123456';a.mkdir()
    result={'prompt':'Find trends','plan':{'task':'EDA'}}
    (a/'results.json').write_text(json.dumps(result))
    s1.save_run(p,a)
    assert s2.restore(tmp_path/'other')==0
    assert s1.restore(tmp_path/'reopened')==1
    restored=tmp_path/'reopened'/p.name/a.name
    assert json.loads((restored/'results.json').read_text())==result
    assert (restored/'cloud_saved').exists()
    s1.delete_project(p)
    assert s1.restore(tmp_path/'empty')==0

def test_verification_payload(monkeypatch):
    import cloud_auth
    monkeypatch.setenv('SUPABASE_URL','https://example.supabase.co')
    url='https://example.supabase.co/auth/v1/verify?token=abcdefghijklmno&type=recovery'
    assert cloud_auth.verification_payload('demo@example.com',url,'recovery')=={'type':'recovery','token_hash':'abcdefghijklmno'}
    assert cloud_auth.verification_payload('demo@example.com','123456','signup')['token']=='123456'
    with pytest.raises(ValueError):
        cloud_auth.verification_payload('demo@example.com',url.replace('example.supabase.co','other.example.com'),'recovery')
    with pytest.raises(ValueError):
        cloud_auth.verification_payload('demo@example.com',url,'signup')

def test_password_change(monkeypatch):
    import cloud_auth
    monkeypatch.setenv('SUPABASE_URL','https://example.supabase.co')
    monkeypatch.setenv('SUPABASE_PUBLISHABLE_KEY','test-key')
    calls=[]
    class Response:
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self):return b'{"id":"test-user"}'
    def request(req,timeout):
        calls.append(req)
        assert req.get_method()=='PUT'
        assert req.full_url=='https://example.supabase.co/auth/v1/user'
        assert json.loads(req.data)=={'password':'new-test-pass'}
        return Response()
    monkeypatch.setattr(cloud_auth.urllib.request,'urlopen',request)
    assert cloud_auth.change_password('test-token','new-test-pass')['id']=='test-user'
    with pytest.raises(ValueError):cloud_auth.change_password('test-token','short')
    assert len(calls)==1
