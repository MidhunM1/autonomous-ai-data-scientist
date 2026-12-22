"""Private, per-user Supabase Storage workspace persistence.

The authenticated user's JWT is used for all requests. No service-role key.
Archives are produced by this app, not accepted from arbitrary uploads.
"""
import io, json, re, threading, time, zipfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from uuid import UUID
import cloud_auth

BUCKET='scientist-workspaces'
MAX_OBJECT=25*1024*1024
MAX_EXPANDED=100*1024*1024
MAX_RESTORE=150*1024*1024
PROJECT=re.compile(r'[0-9a-f]{16}')
RUN=re.compile(r'\d{8}-\d{6}-\d{6}')
FILES={'results.json','input.csv','clean.csv','model.json','reference.json','predictions.csv','report.pdf','statistics.csv','anomalies.csv','forecast.csv','engine.py','questions.py','evidence.py','special.py','providers.py','intake.py','report.py','api.py','requirements.txt','replay.json','README.txt','README.md','job.json','profile.csv','correlation.csv','breakdown.csv','segments.csv','confusion.csv','config.json','RUN.txt'}

class CloudError(RuntimeError): pass

def project_id(value):
    if not PROJECT.fullmatch(value): raise CloudError('Invalid project identifier.')
    return value

def run_id(value):
    if not RUN.fullmatch(value): raise CloudError('Invalid experiment identifier.')
    return value

def pack_run(folder):
    folder=Path(folder)
    run_id(folder.name)
    if not (folder/'results.json').is_file(): raise CloudError('Experiment is not complete.')
    out=io.BytesIO()
    size=0
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            if p.is_symlink() or p.name not in FILES or not p.is_file(): continue
            size+=p.stat().st_size
            if size>MAX_EXPANDED: raise CloudError('Experiment is too large for cloud history. Export the local ZIP.')
            z.write(p,p.name)
    data=out.getvalue()
    if len(data)>MAX_OBJECT: raise CloudError('Experiment archive exceeds 25 MB. Export the local ZIP.')
    return data

def unpack_run(data,folder):
    if len(data)>MAX_OBJECT: raise CloudError('Cloud experiment exceeds the restore limit.')
    folder=Path(folder); run_id(folder.name)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos=z.infolist()
        if len(infos)>len(FILES) or sum(x.file_size for x in infos)>MAX_EXPANDED:
            raise CloudError('Cloud experiment archive is too large.')
        names=[x.filename for x in infos]
        if len(set(names))!=len(names) or any(x not in FILES for x in names) or 'results.json' not in names:
            raise CloudError('Invalid cloud experiment archive.')
        # Validate before changing the local workspace.
        result=json.loads(z.read('results.json'))
        if not isinstance(result,dict) or not isinstance(result.get('prompt'),str):
            raise CloudError('Invalid experiment metadata.')
        folder.mkdir(parents=True,exist_ok=True)
        for x in infos:
            (folder/x.filename).write_bytes(z.read(x))

class Store:
    def __init__(self,session):
        self.uid=str(UUID(session['user']['id']))
        self.token=session['access_token']; self.refresh=session.get('refresh_token','')
        self.expiry=time.time()+int(session.get('expires_in',3600))
        self.lock=threading.RLock()
    def _access(self,force=False):
        with self.lock:
            if force or time.time()>self.expiry-60:
                if not self.refresh: raise CloudError('Please sign in again.')
                s=cloud_auth.call('token?grant_type=refresh_token',{'refresh_token':self.refresh})
                if str(UUID(s['user']['id']))!=self.uid: raise CloudError('Authentication changed.')
                self.token=s['access_token']; self.refresh=s.get('refresh_token',self.refresh)
                self.expiry=time.time()+int(s.get('expires_in',3600))
            return self.token
    def _request(self,path,method='GET',data=None,content='application/json',extra=None):
        url,key=cloud_auth.config()
        for retry in range(2):
            token=self._access(force=bool(retry))
            headers={'apikey':key,'Authorization':'Bearer '+token,'Content-Type':content,**(extra or {})}
            try:
                with urlopen(Request(url+'/storage/v1/'+path,data=data,method=method,headers=headers),timeout=45) as r:
                    value=r.read(MAX_OBJECT+1)
                    if len(value)>MAX_OBJECT: raise CloudError('Cloud object exceeds 25 MB restore limit.')
                    return value
            except HTTPError as e:
                if e.code==401 and retry==0: continue
                raise CloudError(f'Cloud storage request failed ({e.code}). Check bucket and access policies.') from None
        raise CloudError('Cloud session expired; please sign in again.')
    def _path(self,pid,filename):
        pid=project_id(pid)
        if filename not in ('title','current.csv') and not (filename.endswith('.zip') and RUN.fullmatch(filename[:-4])):
            raise CloudError('Invalid cloud object name.')
        return f'{self.uid}/{pid}/{filename}'
    def _list(self,prefix):
        rows=[]
        for offset in range(0,501,100):
            data=json.dumps({'prefix':prefix,'limit':100,'offset':offset,'sortBy':{'column':'name','order':'asc'}}).encode()
            page=json.loads(self._request(f'object/list/{BUCKET}',method='POST',data=data))
            if not isinstance(page,list):raise CloudError('Unexpected cloud listing response.')
            rows.extend(page)
            if len(page)<100:return rows
        raise CloudError('Too many cloud entries. Export and archive older projects.')
    def _put(self,pid,name,data,mime='application/octet-stream'):
        if len(data)>MAX_OBJECT:raise CloudError('Cloud object exceeds 25 MB.')
        path=self._path(pid,name)
        self._request(f'object/{BUCKET}/{quote(path,safe="/")}',method='POST',data=data,content=mime,extra={'x-upsert':'true'})
    def _get(self,pid,name):
        path=self._path(pid,name)
        return self._request(f'object/authenticated/{BUCKET}/{quote(path,safe="/")}')
    def save_title(self,p):
        self._put(p.name,'title',(p/'title').read_bytes(),'text/plain; charset=utf-8')
    def save_dataset(self,p):
        if (p/'current.csv').is_file():self._put(p.name,'current.csv',(p/'current.csv').read_bytes(),'text/csv')
    def save_run(self,p,a):
        self.save_title(p)
        self.save_dataset(p)
        self._put(p.name,run_id(a.name)+'.zip',pack_run(a),'application/zip')
        (a/'cloud_saved').write_text('saved',encoding='utf8')
    def restore(self,home):
        home=Path(home); home.mkdir(parents=True,exist_ok=True)
        count=0; total=0
        rows=self._list(self.uid)
        for project in rows:
            pid=project.get('name','')
            if not PROJECT.fullmatch(pid): continue
            names={i['name'] for i in self._list(f'{self.uid}/{pid}') if isinstance(i.get('name'),str)}
            if 'title' not in names:continue
            p=home/pid; p.mkdir(exist_ok=True)
            label=self._get(pid,'title')
            if len(label)>1000:raise CloudError('Invalid cloud project title.')
            (p/'title').write_bytes(label)
            if 'current.csv' in names:
                body=self._get(pid,'current.csv'); total+=len(body)
                if total>MAX_RESTORE: raise CloudError('Cloud workspace exceeds 150 MB restore budget.')
                (p/'current.csv').write_bytes(body)
            for name in sorted(names,reverse=True):
                if not name.endswith('.zip') or not RUN.fullmatch(name[:-4]):continue
                body=self._get(pid,name);total+=len(body)
                if total>MAX_RESTORE: raise CloudError('Cloud workspace exceeds 150 MB restore budget.')
                a=p/name[:-4];unpack_run(body,a)
                (a/'cloud_saved').write_text('restored',encoding='utf8');count+=1
        return count
    def delete_project(self,p):
        pid=project_id(p.name)
        names=[i['name'] for i in self._list(f'{self.uid}/{pid}') if isinstance(i.get('name'),str)]
        paths=[self._path(pid,n) for n in names if n in ('title','current.csv') or (n.endswith('.zip') and RUN.fullmatch(n[:-4]))]
        if paths:self._request(f'object/{BUCKET}',method='DELETE',data=json.dumps({'prefixes':paths}).encode())
