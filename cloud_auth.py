"""Optional Supabase Auth via its HTTPS API. No service-role credential needed."""
import json, os, re, urllib.request, urllib.error
from pathlib import Path
from urllib.parse import urlparse, urlencode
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

def verify_signup(email,token):
    return call('verify',{'email':email,'token':token,'type':'signup'})

def recover(email):
    return call('recover',{'email':email})

def confirm_recovery(email,token,password):
    session=call('verify',{'email':email,'token':token,'type':'recovery'})
    if not session.get('access_token'):raise ValueError('Recovery code invalid.')
    url,key=config()
    req=urllib.request.Request(url+'/auth/v1/user',method='PUT',data=json.dumps({'password':password}).encode(),
        headers={'apikey':key,'Authorization':'Bearer '+session['access_token'],'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=15) as r:return json.load(r)

def sign_out(access):
    try:call('logout',{},access)
    except Exception:pass

def user_folder(root,session):
    # Stable, validated UUID from Supabase, never a path supplied by the browser.
    ident=str(UUID(session['user']['id']))
    p=Path(root)/('cloud-'+ident)
    p.mkdir(exist_ok=True,parents=True)
    return p
