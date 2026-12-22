"""Optional Supabase Auth via its HTTPS API. No service-role credential needed."""
import json, os, re, urllib.request, urllib.error
from pathlib import Path
from urllib.parse import urlparse, urlencode, parse_qs
from uuid import UUID

def config():
    return os.getenv('SUPABASE_URL','').rstrip('/'), os.getenv('SUPABASE_PUBLISHABLE_KEY','') or os.getenv('SUPABASE_ANON_KEY','')

def enabled():
    url,key=config()
    return bool(url and key and urlparse(url).scheme=='https' and urlparse(url).hostname and urlparse(url).hostname.endswith('.supabase.co'))

def call(path,payload=None,access=None):
    if not enabled(): raise ValueError('Supabase configuration is missing.')
    url,key=config()
    headers={'apikey':key,'Content-Type':'application/json'}
    if access: headers['Authorization']='Bearer '+access
    req=urllib.request.Request(url+'/auth/v1/'+path,
        data=None if payload is None else json.dumps(payload).encode(),headers=headers)
    try:
        with urllib.request.urlopen(req,timeout=15) as r:return json.load(r)
    except urllib.error.HTTPError as e:
        # Never log secrets, tokens, emails or response body.
        raise ValueError(f'Authentication request unsuccessful ({e.code}). Verify credentials, email confirmation and rate limits.') from None

def sign_in(email,password):
    return call('token?grant_type=password',{'email':email,'password':password})

def register(email,password):
    return call('signup',{'email':email,'password':password})

def verification_payload(email,token,kind):
    token=token.strip()
    if token.startswith('https://'):
        link=urlparse(token)
        if link.scheme!='https' or link.netloc!=urlparse(config()[0]).netloc or link.path!='/auth/v1/verify':
            raise ValueError('Use the original verification link from the email.')
        params=parse_qs(link.query)
        if params.get('type',[''])[0]!=kind:raise ValueError('This email link is for a different action.')
        code=params.get('token',[''])[0] or params.get('token_hash',[''])[0]
        if not re.fullmatch(r'[A-Za-z0-9_-]{12,300}',code):raise ValueError('Invalid email verification link.')
        return {'token_hash':code,'type':kind}
    if not re.fullmatch(r'\d{6,10}',token):raise ValueError('Enter the verification code or copy the original email link.')
    return {'email':email,'token':token,'type':kind}

def verify_signup(email,token):
    return call('verify',verification_payload(email,token,'signup'))

def recover(email):
    return call('recover',{'email':email})

def confirm_recovery(email,token,password):
    session=call('verify',verification_payload(email,token,'recovery'))
    if not session.get('access_token'):raise ValueError('Recovery code invalid.')
    return change_password(session['access_token'],password)

def change_password(access,password):
    if len(password)<10:raise ValueError('Use at least 10 password characters.')
    if not access:raise ValueError('Sign in again first.')
    url,key=config()
    req=urllib.request.Request(url+'/auth/v1/user',method='PUT',data=json.dumps({'password':password}).encode(),
        headers={'apikey':key,'Authorization':'Bearer '+access,'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=15) as r:return json.load(r)
    except urllib.error.HTTPError as exc:
        raise ValueError(f'Password change rejected ({exc.code}). Sign in again or use Forgot password.') from None

def sign_out(access):
    try:call('logout',{},access)
    except Exception:pass

def user_folder(root,session):
    # Stable, validated UUID from Supabase, never a path supplied by the browser.
    ident=str(UUID(session['user']['id']))
    p=Path(root)/('cloud-'+ident)
    p.mkdir(exist_ok=True,parents=True)
    return p
