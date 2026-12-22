"""Chat-first Autonomous AI Data Scientist: files + request -> background analysis."""
import datetime, hashlib, io, json, os, secrets, shutil, tempfile
from pathlib import Path
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from engine import run, predict, drift
from intake import load
from dashboard import display
from jobs import submit, status as job_status
from providers import connection, session_keys
import cloud_auth, cloud_store

st.set_page_config(page_title='Autonomous AI Data Scientist', page_icon='📊', layout='wide', initial_sidebar_state='auto')
load_dotenv(Path(__file__).with_name('.env'),override=False)
# Streamlit Cloud injects settings via secrets; local .env remains optional.
for name in ('SUPABASE_URL','SUPABASE_PUBLISHABLE_KEY','SUPABASE_ANON_KEY',
             'GEMINI_API_KEY','GROQ_API_KEY','MANAGED_PROVIDER_OWNER_ID'):
    if not os.getenv(name):
        try:
            if st.secrets.get(name): os.environ[name]=str(st.secrets[name])
        except Exception: pass
ss=st.session_state
public=os.getenv('PUBLIC_DEMO')=='1'
root=Path(os.getenv('DATA_ROOT','private'))
root.mkdir(exist_ok=True,parents=True)
st.markdown("""
<style>
.block-container{max-width:1120px;padding:2.1rem 2.6rem 6rem}
h1,h2,h3{letter-spacing:-.045em}
[data-testid="stSidebar"]{border-right:1px solid #294953}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{line-height:1.5}
[data-testid="stChatMessage"]{border-radius:16px;padding:1.05rem;background:rgba(100,150,145,.06)}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]){background:rgba(12,128,106,.12)}
[data-testid="stChatInput"]{border-radius:18px!important}
[data-testid="stMetric"]{padding:12px 16px;background:rgba(12,128,106,.07);border-radius:12px;border-left:3px solid #0c806a}
[data-testid="stMetricValue"]{font-size:1.65rem}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
button[kind="primary"],button[kind="primaryFormSubmit"]{border-radius:10px;background:#0c806a!important;border-color:#0c806a!important;color:white!important}
button[kind="secondary"]{border-radius:10px}
.brand{display:flex;align-items:center;gap:11px;font-size:17px;line-height:1.25;font-weight:750;letter-spacing:-.5px;margin:12px 0 21px}
.brand i{display:inline-flex;align-items:center;justify-content:center;min-width:38px;height:38px;border-radius:11px;background:#0c806a;color:white;font-style:normal;font-size:26px}
.welcome{padding:32px 0 18px}
.welcome h1{font-size:clamp(29px,4vw,46px);line-height:1.12;margin:10px 0}
.welcome p{font-size:17px;color:#70858a;max-width:610px}
.brand-panel{padding:48px 32px;background:linear-gradient(150deg,#122b33,#174d4d);color:#f4fffb;border-radius:24px;min-height:430px}
.brand-panel h1{color:white;font-size:42px;margin:45px 0 15px}
.brand-panel p{color:#d0e7e4;font-size:17px}
.brand-panel .bars{display:flex;gap:8px;height:99px;align-items:end;margin-top:45px}
.brand-panel .bars span{width:14px;border-radius:4px;background:#67c6a7}
@media(max-width:900px){[data-testid="stHorizontalBlock"]{flex-wrap:wrap!important}[data-testid="stColumn"]{min-width:min(100%,230px)!important;flex:1 1 230px!important}}
@media(max-width:640px){.block-container{padding:1.4rem 1rem 6rem}.brand-panel{padding:22px;min-height:0}.brand-panel h1{font-size:30px;margin-top:20px}.brand-panel .bars{display:none}}
</style>""",unsafe_allow_html=True)

def brand():
    st.markdown('<div class="brand"><i>∿</i><span>Autonomous AI<br>Data Scientist</span></div>',unsafe_allow_html=True)

def guest():
    ss.user=Path(tempfile.mkdtemp(prefix='scientist-guest-'))
    ss.is_demo=True
    st.rerun()

def enter_cloud(session,email):
    store=cloud_store.Store(session)
    home=Path(tempfile.mkdtemp(prefix='scientist-cloud-'))
    try: store.restore(home)
    except Exception:
        shutil.rmtree(home,ignore_errors=True)
        raise
    ss.user=home
    ss.email=email
    ss.cloud_store=store
    st.rerun()

def local_auth(mode,email,pwd):
    path=root/hashlib.sha256(email.encode()).hexdigest()
    key=path/'auth'
    if mode=='Create account':
        if path.exists():raise ValueError('Email already registered.')
        path.mkdir()
        salt=secrets.token_bytes(16)
        key.write_bytes(salt+hashlib.scrypt(pwd.encode(),salt=salt,n=16384,r=8,p=1))
    elif not key.exists():raise ValueError('Invalid email or password.')
    if not key.exists():raise ValueError('Invalid email or password.')
    stored=key.read_bytes()
    candidate=stored[:16]+hashlib.scrypt(pwd.encode(),salt=stored[:16],n=16384,r=8,p=1)
    if not secrets.compare_digest(candidate,stored):raise ValueError('Invalid email or password.')
    ss.user=path
    ss.email=email
    st.rerun()

def auth_page():
    left,right=st.columns([1,1],gap='large')
    with left:
        st.markdown('<div class="brand-panel"><div class="brand"><i>∿</i><span>Autonomous AI<br>Data Scientist</span></div><h1>Ask your data.<br>Find the answer.</h1><p>One conversation, from raw data to analysis, charts, predictions and reports.</p><div class="bars">'+''.join(f'<span style="height:{20+(i*19)%80}px"></span>' for i in range(13))+'</div></div>',unsafe_allow_html=True)
    with right:
        mode=ss.get('auth_mode','Sign in')
        cloud=cloud_auth.enabled()
        st.header({'Sign in':'Welcome back','Create account':'Create your account','Verify email':'Verify your email','Forgot password':'Reset your password','Reset password':'Choose a new password'}[mode])
        st.caption('Sign in to your private analysis workspace.' if mode=='Sign in' else 'Use the email address associated with your account.')
        with st.form('account_'+mode):
            email=st.text_input('Email address',value=ss.get('auth_email',''),placeholder='you@example.com').strip().lower()
            pwd=st.text_input('Password' if mode!='Reset password' else 'New password',type='password') if mode in ('Sign in','Create account','Reset password') else ''
            code=st.text_input('Code or original email link',type='password') if mode in ('Verify email','Reset password') else ''
            label={'Forgot password':'Send reset email','Verify email':'Verify email','Reset password':'Change password'}.get(mode,mode)
            if st.form_submit_button(label,type='primary',use_container_width=True):
                try:
                    if '@' not in email:raise ValueError('Enter a valid email address.')
                    if mode in ('Create account','Reset password') and len(pwd)<10:raise ValueError('Use at least 10 password characters.')
                    ss.auth_email=email
                    if mode=='Forgot password':
                        if not cloud:raise ValueError('Email recovery requires Supabase configuration.')
                        cloud_auth.recover(email);ss.auth_mode='Reset password';ss.auth_notice='Check your email for the recovery link or code.';st.rerun()
                    elif mode=='Reset password':
                        cloud_auth.confirm_recovery(email,code,pwd);ss.auth_mode='Sign in';ss.auth_notice='Password changed. Sign in again.';st.rerun()
                    elif mode=='Verify email':
                        session=cloud_auth.verify_signup(email,code)
                        if session.get('access_token'):enter_cloud(session,email)
                        ss.auth_mode='Sign in';ss.auth_notice='Email verified. Sign in.';st.rerun()
                    elif cloud:
                        if mode=='Create account':
                            session=cloud_auth.register(email,pwd)
                            if session.get('access_token'):enter_cloud(session,email)
                            ss.auth_mode='Verify email';ss.auth_notice='Confirm your email with the original link or code.';st.rerun()
                        else:enter_cloud(cloud_auth.sign_in(email,pwd),email)
                    elif public:raise ValueError('Cloud authentication is not configured. Use guest mode.')
                    else:local_auth(mode,email,pwd)
                except (ValueError,cloud_store.CloudError) as exc:st.error(str(exc))
                except Exception:st.error('Authentication or storage unavailable. Try again.')
        if ss.get('auth_notice'):st.info(ss.pop('auth_notice'))
        if mode=='Sign in':
            c1,c2=st.columns(2)
            if c1.button('Create account',use_container_width=True):ss.auth_mode='Create account';st.rerun()
            if c2.button('Forgot password?',use_container_width=True):ss.auth_mode='Forgot password';st.rerun()
            if cloud and st.button('Verify email',type='tertiary'):ss.auth_mode='Verify email';st.rerun()
        else:
            if st.button('Back to sign in'):ss.auth_mode='Sign in';st.rerun()
        if st.button('Try without an account',type='tertiary'):guest()
        if not cloud:st.caption('Local accounts stay on this installation; password recovery requires Supabase.')
        elif public:st.caption('Guest conversations are temporary. Signed-in conversations sync to your account.')

if 'user' not in ss:
    auth_page()
    st.stop()

home=ss.user
store=ss.get('cloud_store')

def effective_keys():
    return session_keys(store.uid if store else None,ss.get('gemini',''),ss.get('groq',''))

def title(p):return (p/'title').read_text(encoding='utf8')
def runs(p):return sorted([a.parent for a in p.glob('*/results.json')])
def read(a):return json.loads(a.read_text(encoding='utf8'))
def new_chat():
    p=home/secrets.token_hex(8)
    p.mkdir()
    (p/'title').write_text('New analysis',encoding='utf8')
    ss.current_chat=p
    return p

def active_job(p):return ss.get('job_'+p.name)
def busy(job):return bool(job and job_status(job.folder).get('state') in ('running','queued'))
def sign_out():
    for k in list(ss.keys()):
        if k.startswith('job_') and hasattr(ss[k],'cancel'):ss[k].cancel()
    if store:cloud_auth.sign_out(store.token)
    ss.clear()
    st.rerun()

def delete_chat(p):
    if busy(active_job(p)):
        st.warning('Cancel the current analysis first.')
        return
    try:
        if store:store.delete_project(p)
        # p is a direct child selected from our own per-user workspace.
        if p.parent.resolve()!=home.resolve():raise ValueError('Invalid chat')
        shutil.rmtree(p)
        ss.pop('job_'+p.name,None)
        ss.pop('pending_'+p.name,None)
        ss.pop('current_chat',None)
        st.rerun()
    except Exception as exc:st.error(str(exc))

projects=sorted((f.parent for f in home.glob('*/title')),key=lambda p:p.stat().st_mtime,reverse=True)
if ss.get('current_chat') not in projects:
    ss.current_chat=projects[0] if projects else new_chat()
    if not projects:projects=[ss.current_chat]
p=ss.current_chat
data=p/'current.csv'
job=active_job(p)
running=busy(job)
history=runs(p)

with st.sidebar:
    brand()
    if st.button('＋ New chat',type='primary',use_container_width=True):
        # Avoid producing arbitrarily many empty conversations.
        if not history and not data.exists() and not running:
            st.rerun()
        new_chat()
        st.rerun()
    st.caption('RECENT CHATS')
    for item in projects:
        name=title(item)
        if st.button(('●  ' if item==p else '')+name[:46],key='chat_'+item.name,use_container_width=True,
                     type='secondary'):
            ss.current_chat=item
            st.rerun()
    st.divider()
    with st.popover('⚙  Settings',use_container_width=True):
        st.caption('AI connections')
        st.write('Keys are kept only in this browser session; never written to conversation history.')
        ss.setdefault('gemini','')
        ss.setdefault('groq','')
        with st.form('connection'):
            gk=st.text_input('Gemini API key',value=ss.gemini,type='password')
            gq=st.text_input('Groq API key',value=ss.groq,type='password')
            if st.form_submit_button('Save keys'):
                ss.gemini=gk.strip();ss.groq=gq.strip()
                st.success('Keys saved for this session.')
        provider=ss.get('provider','Gemini')
        if st.button('Test selected model'):
            try:
                cfg=connection(*effective_keys(),planning=True,provider=provider)
                result,who=cfg.ask('Return the JSON object {"ok":true}.')
                if result.get('ok') is True:st.success(who+' is connected.')
                else:st.warning('Model responded but returned unexpected JSON.')
            except Exception as exc:st.error(str(exc))
        st.divider()
        label=st.text_input('Chat name',value=title(p),key='rename_'+p.name)
        if st.button('Rename chat') and label.strip():
            (p/'title').write_text(label.strip()[:100],encoding='utf8')
            try:
                if store:store.save_title(p)
                st.rerun()
            except Exception as exc:st.error(str(exc))
        if store:
            st.divider()
            with st.form('change_password'):
                st.caption('Account password')
                new_pwd=st.text_input('New password',type='password')
                confirm_pwd=st.text_input('Confirm new password',type='password')
                if st.form_submit_button('Change password'):
                    try:
                        if running:raise ValueError('Wait for the analysis to finish.')
                        if new_pwd!=confirm_pwd:raise ValueError('Passwords do not match.')
                        cloud_auth.change_password(store._access(),new_pwd)
                        st.success('Password changed. Use the new password next time you sign in.')
                    except Exception as exc:st.error(str(exc))
        st.caption('Theme can also be changed in the Streamlit settings menu.')
    with st.popover('Delete chat',use_container_width=True):
        st.warning('Permanently delete this conversation and its saved dataset and results?')
        if st.button('Delete permanently',type='primary'):delete_chat(p)
    st.caption(ss.get('email','Guest · temporary conversation'))
    if st.button('Sign out',use_container_width=True):sign_out()

header,selector=st.columns([3,1],vertical_alignment='center')
with header:
    if history or data.exists():st.subheader(title(p))
with selector:
    provider=st.selectbox('Answer model',['Gemini','Groq','Local analysis'],key='provider')
cfg=connection(*effective_keys(),planning=provider!='Local analysis',provider=provider)
if provider!='Local analysis' and not cfg.available():
    st.caption(f'{provider} key not configured. Calculations still run locally. Add a key in Settings.')
elif provider!='Local analysis':
    st.caption(f'{provider} receives your question, schema and computed findings for planning and interpretation.')
if store:st.caption('Private cloud conversation')
elif ss.get('is_demo'):st.caption('Guest session · download results before leaving')

def submit_request(prompt,upload=None):
    if not prompt.strip():raise ValueError('Describe what you want to learn or predict.')
    if len(prompt)>3000:raise ValueError('Keep the request under 3,000 characters.')
    if not upload and not data.exists():raise ValueError('Attach a dataset using the plus button, or use the example.')
    if upload and upload.size>25*1024*1024:raise ValueError('Upload limit is 25 MB.')
    if busy(active_job(p)):raise ValueError('An analysis is already running in this chat.')
    # Snapshot the chat, prompt, provider and file; the worker never accesses Streamlit state.
    gk,gq=effective_keys()
    selected=provider
    file_name=upload.name if upload else 'saved dataset'
    raw=upload.getvalue() if upload else None
    document=bool(upload and Path(file_name).suffix.lower() in ('.pdf','.jpg','.jpeg','.png','.webp'))
    if document and public and not gk:raise ValueError('PDF and image table extraction requires a Gemini key. Add it in Settings.')
    prev=read(history[-1]/'results.json').get('plan') if history and not upload else None
    if title(p)=='New analysis':
        (p/'title').write_text(prompt.strip().replace('\n',' ')[:60],encoding='utf8')
    folder=p/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    def work(log):
        log('Reading uploaded data')
        d=load(file_name,raw,gk) if raw is not None else pd.read_csv(data)
        if d.size>3000000 or len(d)>100000 or len(d.columns)>500:
            raise ValueError('Limit: 100,000 rows, 500 columns and 3 million cells.')
        run(d,task='Auto',target=None,prompt=prompt,out=folder,log=log,key=gk,groq=gq,
            planning=selected!='Local analysis',prior=prev,provider=selected)
        # Update active dataset only after a successful run; cancelled uploads leave it unchanged.
        shutil.copyfile(folder/'input.csv',data)
        if store:
            log('Saving private conversation')
            store.save_run(p,folder)
    ss['job_'+p.name]=submit(folder,work)
    ss['pending_'+p.name]={'prompt':prompt,'file':file_name,'folder':folder}
    st.rerun()

def answers():
    for i,a in enumerate(history):
        r=read(a/'results.json')
        with st.chat_message('user'):
            st.write(r['prompt'])
        with st.chat_message('assistant'):
            if i==len(history)-1:
                display(a,chat=True)
                if store and not (a/'cloud_saved').exists() and not running:
                    st.warning('This result is local only until cloud sync succeeds.')
                    if st.button('Retry cloud save',key='save_'+a.name):
                        try:store.save_run(p,a);st.rerun()
                        except Exception as exc:st.error(str(exc))
            else:
                for line in r.get('findings',[])[:2]:st.write(line)
                for col,(label,value) in zip(st.columns(min(3,max(1,len(r.get('facts',[]))))),r.get('facts',[])[:3]):
                    col.metric(label,value)
                with st.expander('View full result'):
                    display(a,chat=True)

def show_job():
    pending=ss.get('pending_'+p.name)
    if not pending or not job:return
    state=job_status(job.folder)
    if state['state']=='complete' or (job.folder/'results.json').exists():
        if state['state'] not in ('running','queued'):return
    if state['state'] in ('running','queued'):
        if (job.folder/'results.json').exists():st.caption('Saving your results…')
        else:
            with st.chat_message('user'):
                st.caption('▤ '+pending['file'])
                st.write(pending['prompt'])
            with st.chat_message('assistant'):
                st.info('Analyzing your data…')
        if st.button('Cancel analysis',key='cancel_'+p.name):job.cancel()
    elif state['state'] in ('cancelled','error') and not (job.folder/'results.json').exists():
        with st.chat_message('user'):st.write(pending['prompt'])
        with st.chat_message('assistant'):
            if state['state']=='cancelled':st.info('Analysis cancelled. You can send another request.')
            else:st.error('Could not complete the analysis: '+state.get('message','Unknown error'))

if not history and not running and not ss.get('pending_'+p.name):
    st.markdown('<div class="welcome"><h1>What would you like to<br>discover in your data?</h1><p>Attach a dataset and ask a question. I can explore, clean, compare, train and explain models automatically.</p></div>',unsafe_allow_html=True)
    st.caption('Try one of these questions with the sample subscription dataset.')
    c1,c2,c3=st.columns(3)
    examples=[(c1,'Churn causes','Why are customers cancelling? Compare churn by subscription plan.'),(c2,'Predict churn','Analyze the data, predict customer churn and compare models.'),(c3,'Explore data','Perform EDA and summarize data quality, missing values and key trends.')]
    for col,label,question in examples:
        if col.button(label,use_container_width=True):
            if not data.exists():
                from demo import sample
                sample().to_csv(data,index=False)
            try:submit_request(question)
            except Exception as exc:st.error(str(exc))
    st.caption('CSV, TSV, Excel, JSON, Parquet, PDF, image tables and ZIP image datasets. Limit: 25 MB.')
if data.exists():
    st.caption('▤ Dataset attached to this conversation · send a follow-up or replace it with a new file.')
answers()
if running:
    @st.fragment(run_every='1s')
    def watch():
        if not busy(job):st.rerun()
        show_job()
    watch()
else:show_job()

message=st.chat_input('Ask your data a question…',accept_file=True,
    file_type=['csv','tsv','xlsx','json','jsonl','parquet','txt','zip','pdf','png','jpg','jpeg','webp'],
    max_chars=3000,disabled=running,key='composer_'+p.name)
if message:
    try:
        prompt=message if isinstance(message,str) else message.text
        files=[] if isinstance(message,str) else message.files
        submit_request(prompt,files[0] if files else None)
    except Exception as exc:st.error(str(exc))
