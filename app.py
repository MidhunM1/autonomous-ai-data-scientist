from engine import run,predict,pd,np,Path,json
import streamlit as st
import io,zipfile,hashlib,secrets,shutil,datetime
st.set_page_config(page_title='Autonomous AI Data Scientist',layout='wide')
st.markdown("""
<style>
.block-container{max-width:1240px;padding:3.4rem 4% 5rem}
h1,h2,h3{letter-spacing:-.045em}
[data-testid=stMetric],[data-testid=stForm],[data-testid=stVerticalBlockBorderWrapper]{border-radius:20px}
[data-testid=stMetric]{padding:15px 20px;background:rgba(54,175,145,.09);border-left:4px solid #21b799}
[data-testid=stFileUploaderDropzone]{border:1.5px dashed #529e97;border-radius:16px;padding:1.5rem;background:rgba(80,172,157,.07)}
button[kind=primary],button[kind=primaryFormSubmit]{background:#087867!important;border-color:#087867!important;color:white!important;min-height:46px;border-radius:12px}
button[kind=primary]:hover{background:#05564c!important}
[data-testid=stRadio] [role=radiogroup]{gap:.6rem;flex-wrap:wrap}
[data-testid=stRadio] label[data-baseweb=radio]{border:1px solid #87959355;border-radius:30px;padding:8px 20px;margin:0}
[data-testid=stRadio] label[data-baseweb=radio]>div:first-child{display:none}
[data-testid=stRadio] label[data-baseweb=radio]:has(input:checked){background:#163047;color:#fff;border-color:#163047}
[data-testid=stRadio] label:focus-within{outline:2px solid #21b799}
.brand{font-size:17px;line-height:1.1;font-weight:750;letter-spacing:-1px;display:flex;align-items:center;gap:10px}
.brand i{background:#087867;color:white;border-radius:11px;padding:1px 10px;font-style:normal}
.banner{position:relative;overflow:hidden;background:radial-gradient(ellipse at 85% 130%,#137972,transparent 55%),#112c3f;border-radius:22px;color:white;padding:30px 34px;margin:6px 0 14px}
.banner strong{font-size:clamp(25px,3.3vw,43px);letter-spacing:-.045em;line-height:1.18;display:block;margin:9px 0;max-width:67%}
.banner small{color:#87e5cb;letter-spacing:.14em;font-weight:600}
.banner span{display:block;color:#cee3ed;max-width:65%;font-size:15px}
.wave{display:flex;align-items:center;gap:4px;position:absolute;right:4%;width:27%;height:80%;top:10%;transform:rotate(-9deg)}
.wave b{flex:1;background:linear-gradient(#d1fa98,#32d5b8);border-radius:10px}
@media(max-width:650px){.wave{display:none}.banner strong,.banner span{max-width:100%}.banner{padding:22px}[data-testid=stRadio] label[data-baseweb=radio]{padding:6px 10px}}
</style>""",unsafe_allow_html=True)
import math,html
def banner(label,heading,sub):
    bars=''.join(f'<b style="height:{14+int(68*(.55+.45*math.sin(i*.31))*(.8+.2*math.cos(i*.65)))}%"></b>' for i in range(38))
    st.markdown(f'<div class="banner"><small>{html.escape(label)}</small><strong>{html.escape(heading)}</strong><span>{html.escape(sub)}</span><div class="wave" aria-hidden="true">{bars}</div></div>',unsafe_allow_html=True)
def brand():
    st.markdown('<div class="brand"><i>&#8767;</i> Autonomous AI Data Scientist</div>',unsafe_allow_html=True)
from intake import load
from dashboard import display
from engine import drift
import os,tempfile
from dotenv import load_dotenv
load_dotenv(Path(__file__).with_name('.env'),override=False)
import cloud_auth,cloud_store
from jobs import submit,status as job_status
ss=st.session_state
root=Path(os.getenv('DATA_ROOT','private'))
root.mkdir(exist_ok=True,parents=True)
public=os.getenv('PUBLIC_DEMO')=='1'
def demo_login():
    ss.user=Path(tempfile.mkdtemp(prefix='scientist-demo-'))
    ss.is_demo=True
    p=ss.user/'example'
    p.mkdir()
    (p/'title').write_text('Example analysis',encoding='utf8')
    from demo import sample
    sample().to_csv(p/'current.csv',index=False)
    ss.next_project=p
    ss['prompt'+p.name]='Why are customers cancelling? Compare plans and predict churn.'
    st.rerun()
def enter_cloud(session):
    store=cloud_store.Store(session)
    home=Path(tempfile.mkdtemp(prefix='scientist-cloud-'))
    try:
        restored=store.restore(home)
    except Exception:
        shutil.rmtree(home,ignore_errors=True)
        raise
    ss.user=home
    ss.cloud_store=store
    ss.cloud_restored=restored
    st.rerun()
if 'user' not in ss and cloud_auth.enabled():
    brand()
    banner('YOUR ACCOUNT','Sign in to your data workspace','Your projects, datasets, results and experiment history are saved to your private cloud account.')
    with st.form('cloud_account'):
        mode=st.radio('Account',['Sign in','Create account','Verify email','Send recovery code','Reset password'],horizontal=True)
        email=st.text_input('Email').strip()
        pwd=st.text_input('Password / new password',type='password')
        code=st.text_input('Email verification code or original link',type='password',help='Paste the code, or copy the original link from the email without opening it.')
        if st.form_submit_button('Continue',type='primary'):
            try:
                if not email or '@' not in email:raise ValueError('Enter a valid email.')
                if mode=='Send recovery code':
                    cloud_auth.recover(email)
                    st.info('Check your email. Copy the original recovery link or code into Reset password.')
                elif mode=='Reset password':
                    if len(pwd)<10:raise ValueError('Use at least 10 password characters.')
                    cloud_auth.confirm_recovery(email,code,pwd)
                    st.success('Password changed. Sign in.')
                elif mode=='Create account':
                    if len(pwd)<10:raise ValueError('Use at least 10 password characters.')
                    session=cloud_auth.register(email,pwd)
                    if session.get('access_token'):enter_cloud(session)
                    else:st.info('Check your email. Confirm by opening the link or paste the original link into Verify email, then sign in.')
                elif mode=='Verify email':
                    session=cloud_auth.verify_signup(email,code)
                    if session.get('access_token'):enter_cloud(session)
                    else:st.success('Email verified. Sign in.')
                else:
                    enter_cloud(cloud_auth.sign_in(email,pwd))
            except (ValueError,cloud_store.CloudError) as exc:st.error(str(exc))
            except Exception:st.error('Authentication or cloud storage unavailable. Try again.')
    if public and st.button('Continue as guest (temporary workspace)'):demo_login()
    st.stop()
if 'user' not in ss and public:
    brand()
    banner('PUBLIC DEMO','Autonomous AI Data Scientist','Try automated data analysis using an isolated temporary workspace. Avoid confidential data.')
    if st.button('Start demo workspace',type='primary'):demo_login()
    st.stop()
if 'user' not in ss:
    brand()
    banner('AI DATA SCIENTIST','Ask your data a question','Find counts, compare groups and test predictions. Get a report with the evidence.')
    _,login,_=st.columns([1,2,1])
    with login.form('account'):
        mode=st.radio('Account',['Sign in','Create account'],horizontal=True)
        name=st.text_input('Username').strip().lower()
        pwd=st.text_input('Password',type='password',help='Use at least 10 characters.')
        if st.form_submit_button('Continue',type='primary'):
            path=root/hashlib.sha256(name.encode()).hexdigest()
            key=path/'auth'
            if not name or len(pwd)<10: st.error('Enter a username and at least 10 password characters.')
            elif mode=='Create account' and path.exists(): st.error('Username unavailable')
            elif mode=='Sign in' and not key.exists(): st.error('Invalid login')
            else:
                salt=secrets.token_bytes(16) if mode=='Create account' else key.read_bytes()[:16]
                digest=salt+hashlib.scrypt(pwd.encode(),salt=salt,n=16384,r=8,p=1)
                if mode=='Create account':
                    path.mkdir()
                    key.write_bytes(digest)
                if secrets.compare_digest(digest,key.read_bytes()):
                    ss.user=path
                    st.rerun()
                else: st.error('Invalid login')
    st.stop()
home=ss.user
store=ss.get('cloud_store')
if store:st.caption('Cloud workspace: signed in. Completed experiments sync privately to your account.')
elif public:st.caption('Guest workspace: experiments are temporary. Export results before leaving.')
projects=list(home.glob('*/title'))
title=lambda p:(p/'title').read_text(encoding='utf8')
logo,switch,create,settings,account=st.columns([2,2.4,1.5,1.5,1.2],vertical_alignment='center')
with logo: brand()
if projects:
    if 'next_project' in ss: ss.project=ss.pop('next_project')
    p=switch.selectbox('Project',[a.parent for a in projects],format_func=title,key='project',label_visibility='collapsed')
if account.button('Sign out',use_container_width=True):
    for key in list(ss.keys()):
        if key.startswith('job_') and hasattr(ss[key],'cancel'):ss[key].cancel()
    if store:cloud_auth.sign_out(store.token)
    ss.clear()
    st.rerun()
if not projects:
    banner('YOUR WORKSPACE','Start with a project','Give your analysis a name to keep datasets, reports and predictions together.')
with create.popover('New project',use_container_width=True) if projects else st.container(border=True):
    new=st.text_input('New project')
    if st.button('Create project') and new.strip():
        p=home/secrets.token_hex(8)
        p.mkdir()
        (p/'title').write_text(new.strip()[:200],encoding='utf8')
        if store:
            try:store.save_title(p)
            except Exception as exc:
                shutil.rmtree(p,ignore_errors=True)
                st.error(str(exc));st.stop()
        ss.next_project=p
        st.rerun()
if not projects: st.stop()
with settings.popover('Settings',use_container_width=True):
    st.write('AI connection')
    st.caption('Leave blank for local analysis. Keys stay in this session.')
    if 'gemini' not in ss: ss.gemini=''
    if 'planning' not in ss: ss.planning=bool(not public and (os.getenv('GEMINI_API_KEY') or os.getenv('GROQ_API_KEY')))
    if 'groq' not in ss: ss.groq=''
    with st.form('connection'):
        newkey=st.text_input('Gemini API key',value=ss.gemini,type='password')
        newgroq=st.text_input('Groq API key (fallback)',value=ss.groq,type='password')
        planning=st.checkbox('Use AI planning and evidence review',value=ss.planning)
        if st.form_submit_button('Save connection'):
            ss.gemini=newkey.strip()
            ss.groq=newgroq.strip()
            ss.planning=planning
    from providers import connection,Connection
    cfg=connection(ss.gemini,ss.groq,True)
    for label,provider_connection in [('Gemini',Connection(gemini=cfg.gemini,enabled=True)),('Groq',Connection(groq=cfg.groq,enabled=True))]:
        if st.button('Test '+label+' connection',key='test_'+label):
            try:
                ans,provider=provider_connection.ask('Return a JSON object with ok set to true.')
                if isinstance(ans,dict) and ans.get('ok') is True:st.success(provider+' responded successfully.')
                else:st.warning('Provider responded, but the JSON was unexpected.')
            except RuntimeError as exc:st.error(str(exc))
    st.caption('Provider configured' if ss.gemini or ss.groq or (not public and (os.getenv('GEMINI_API_KEY') or os.getenv('GROQ_API_KEY'))) else 'Local analysis active')
    with st.expander('Project settings'):
        label=st.text_input('Name',title(p))
        if st.button('Rename') and label.strip():
            old=title(p)
            (p/'title').write_text(label.strip()[:200],encoding='utf8')
            if store:
                try:store.save_title(p)
                except Exception as exc:
                    (p/'title').write_text(old,encoding='utf8');st.error(str(exc));st.stop()
            st.rerun()
        if st.checkbox('Delete all project data',key=str(p)) and st.button('Delete project'):
            active=ss.get('job_'+str(p))
            if active and job_status(active.folder)['state'] in ('queued','running'): st.warning('Cancel the analysis first.')
            else:
                if store:
                    try:store.delete_project(p)
                    except Exception as exc:st.error(str(exc));st.stop()
                shutil.rmtree(p)
                st.rerun()
page=st.radio('Workspace',['Analyze','Explore','History','Predict'],horizontal=True,label_visibility='collapsed')
runs=sorted([a.parent for a in p.glob('*/results.json')],reverse=True)
data=p/'current.csv'
heading,sub={
    'Analyze':('What do you want to find out?','Ask for a number, an explanation or a prediction. Your answer and charts appear below.'),
    'Explore':('Explore your dataset','Inspect distributions, compare numeric columns and review summary statistics.'),
    'History':('Experiment history','Reopen a result, compare scores or download a report.'),
    'Predict':('Predict new outcomes','Use a trained model with one record or a batch of rows.')}[page]
banner(title(p).upper(),heading,sub)
def read(a): return json.loads(a.read_text())
def main():
    if page=='Analyze':
        left,right=st.columns([1,1],gap='medium')
        last=ss.get('last'+p.name)
        if last and not last.exists(): last=None
        if not last and runs and data.exists() and (runs[0]/'input.csv').exists():
            import filecmp
            if filecmp.cmp(data,runs[0]/'input.csv',shallow=False): last=runs[0]
        with left.container(border=True):
            st.subheader('Dataset')
            upload=st.file_uploader('Drop a dataset here',type=['csv','tsv','xlsx','parquet','json','jsonl','zip','png','jpg','jpeg','webp','pdf'],key='file'+p.name)
            st.caption('Tables or ZIPs with one image folder per class. Screenshots and PDF tables require Gemini and are sent to Google when you run.')
            if ss.planning:
                st.caption('AI review sends your question, schema and computed findings to the configured provider. Disable this for confidential data.')
            if not upload and data.exists():
                st.caption('Using your saved dataset')
                st.dataframe(pd.read_csv(data,nrows=4),hide_index=True)
            if not upload and not data.exists():
                if st.button('Load synthetic subscription example'):
                    from demo import sample
                    sample().to_csv(data,index=False)
                    if store:store.save_dataset(p)
                    ss['prompt'+p.name]='Why are customers cancelling? How many cancelled by plan? Predict churn too.'
                    st.rerun()
        with right.container(border=True):
            st.subheader('Your request')
            prompt=st.text_area('What would you like to know?',height=134,placeholder='How many customers cancelled and why? Compare plans and predict churn.',key='prompt'+p.name)
            st.caption('Try “Predict the label for each row”, “Find customer segments” or “Summarize missing data”.')
            bg=st.checkbox('Run in background',value=public,disabled=public)
            active=ss.get('job_'+str(p))
            state=job_status(active.folder) if active else {}
            busy=state.get('state') in ('running','queued')
            go=st.button('Analyze and show results',type='primary',use_container_width=True,disabled=busy)
        if active:
            st.caption('Background job: '+state.get('state','unknown')+' | '+state.get('message',''))
            if busy:
                c1,c2=st.columns(2)
                if c1.button('Refresh progress'):st.rerun()
                if c2.button('Cancel analysis'):active.cancel();st.rerun()
            elif (active.folder/'results.json').exists():
                ss['last'+p.name]=active.folder
                last=active.folder
                if st.button('Dismiss job status'):
                    ss.pop('job_'+str(p),None)
                    st.rerun()
        if go:
            if len(prompt)>2000:st.warning('Keep questions under 2,000 characters.');return
            if upload and upload.size>25*1024*1024:st.warning('Upload limit is 25 MB.');return
            if not prompt.strip(): st.warning('Describe the result you want.'); return
            if not upload and not data.exists(): st.warning('Upload a dataset first.'); return
            with st.status('Reading data',expanded=True) as status:
                if public and upload and upload.name.lower().endswith(('.png','.jpg','.jpeg','.webp','.pdf')) and not ss.gemini: raise ValueError('Provide your own Gemini key for document extraction.')
                d=load(upload.name,upload.getvalue(),ss.gemini) if upload else pd.read_csv(data)
                if d.size>3000000 or len(d)>100000: raise ValueError('Dataset is too large. Limit: 100,000 rows and 3 million cells.')
                previous=read(last/'results.json').get('plan') if last and (not upload or (last/'input.csv').read_bytes()==d.to_csv(index=False).encode('utf-8')) else None
                a=p/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
                a.mkdir()
                if bg:
                    gk,gq,use_ai=ss.gemini,ss.groq,ss.planning
                    d.to_csv(data,index=False)
                    def work(log):
                        run(d,task='Auto',target=None,prompt=prompt,out=a,log=log,key=gk,groq=gq,planning=use_ai,prior=previous)
                        if store:
                            log('Saving private cloud experiment')
                            store.save_run(p,a)
                    ss['job_'+str(p)]=submit(a,work)
                    ss['source'+p.name]=getattr(upload,'file_id',None)
                    st.rerun()
                try:
                    r=run(d,task='Auto',target=None,prompt=prompt,out=a,log=st.write,key=ss.gemini,groq=ss.groq,planning=ss.planning,prior=previous)
                except Exception:
                    status.update(label='Could not finish this analysis',state='error')
                    raise
                if upload: shutil.copy(a/'input.csv',data)
                if store:
                    try:store.save_run(p,a)
                    except Exception as exc:st.warning('Analysis is local only: '+str(exc))
                ss['last'+p.name]=a
                ss['source'+p.name]=getattr(upload,'file_id',None)
                status.update(label='Analysis complete',state='complete',expanded=False)
        a=ss.get('last'+p.name,last)
        if a and (a/'results.json').exists() and (go or not upload or ss.get('source'+p.name)==getattr(upload,'file_id',None)):
            if store:
                if (a/'cloud_saved').exists():st.success('Saved to your private cloud history.')
                elif not busy:
                    st.warning('This result is local only; sync before signing out.')
                    if st.button('Retry cloud save'):
                        try:store.save_run(p,a);st.rerun()
                        except Exception as exc:st.error(str(exc))
            if not go: st.caption('Latest saved answer for this project')
            display(a)
        return
    elif page=='Explore':
        if not data.exists(): st.info('Run an analysis first.'); return
        d=pd.read_csv(data)
        if page=='Explore':
            a,b=st.columns(2)
            k=a.selectbox('Distribution',d.columns)
            s=d[k]
            a.bar_chart(pd.cut(s,20).astype(str).value_counts(sort=False) if pd.api.types.is_numeric_dtype(s) else s.value_counts().head(20))
            nums=d.select_dtypes('number').columns
            if len(nums)>1:
                axes=b.multiselect('Compare two columns',nums,default=list(nums[:2]),max_selections=2)
                if len(axes)==2: b.scatter_chart(d.head(5000),x=axes[0],y=axes[1])
            st.dataframe(d.describe(include='all').T)
            return
    else:
        if page=='Predict': runs[:]=[f for f in runs if (f/'model.json').exists()]
        if not runs: st.info('Run an experiment first.'); return
        a=st.selectbox('Experiment',runs,format_func=lambda a:datetime.datetime.strptime(a.name,'%Y%m%d-%H%M%S-%f').strftime('%d %b %Y, %H:%M')+' · '+read(a/'results.json')['task']+' · '+read(a/'results.json')['prompt'][:55])
        r=read(a/'results.json')
        if page=='History':
            if store and (a/'cloud_saved').exists():st.caption('Saved cloud experiment')
            display(a)
        elif (a/'model.json').exists():
            st.caption(r['prompt'])
            m=read(a/'model.json')
            batch=st.file_uploader('Batch CSV',type='csv')
            if batch: x=pd.read_csv(batch)
            else:
                fields=st.columns(3)
                x=pd.DataFrame([{k:fields[i%3].selectbox(k,v,key='cat'+a.name+k) if isinstance(v[0],str) else fields[i%3].number_input(k,value=v[0],key='num'+a.name+k) for i,(k,v) in enumerate(m['schema'].items())}])
            if st.button('Predict',type='primary'):
                if len(x)>=10 and (a/'reference.json').exists():
                    alerts=drift(x,read(a/'reference.json'))
                    for note in alerts: st.warning(note)
                    if not alerts: st.caption('No large shifts detected by the input monitoring checks.')
                x['prediction']=predict(x,m)
                st.dataframe(x)
                st.download_button('Download predictions',x.to_csv(index=False),'predictions.csv')
        else: st.info('Select an experiment with a trained model.')
try: main()
except Exception as e: st.error(str(e))


