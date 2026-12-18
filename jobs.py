"""Bounded thread runner, cancellation at graph-stage boundaries and durable status."""
import json, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

class Cancelled(RuntimeError): pass
_POOL=ThreadPoolExecutor(max_workers=2,thread_name_prefix='analysis')
_LOCK=threading.Lock()
_ACTIVE=set()
_STATUS_LOCK=threading.Lock()

def status(folder):
    path=Path(folder)/'job.json'
    try:
        with _STATUS_LOCK:return json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError):return {'state':'unknown','message':'No state available'}

@dataclass
class Job:
    folder: Path
    stop: threading.Event
    def cancel(self):self.stop.set()

def submit(folder,fn):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    with _LOCK:
        if len(_ACTIVE)>=4:raise ValueError('The analysis queue is full. Try again shortly.')
        if folder.resolve() in _ACTIVE:raise ValueError('Job already running.')
        _ACTIVE.add(folder.resolve())
    ev=threading.Event()
    def update(state,message):
        tmp=folder/'job.tmp'
        with _STATUS_LOCK:
            tmp.write_text(json.dumps(dict(state=state,message=message,updated=time.time())),encoding='utf8')
            for attempt in range(8):
                try:
                    tmp.replace(folder/'job.json')
                    break
                except PermissionError:
                    if attempt == 7: raise
                    time.sleep(.05)
    def progress(msg):
        if ev.is_set():raise Cancelled('Cancelled before the next stage.')
        update('running',str(msg))
    def execute():
        try:
            progress('Starting analysis')
            fn(progress)
            update('complete','Analysis saved.')
        except Cancelled:
            update('cancelled','Cancelled at a stage boundary.')
        except Exception as exc:
            update('error',str(exc)[:600])
        finally:
            with _LOCK:_ACTIVE.discard(folder.resolve())
    update('queued','Waiting for a worker')
    _POOL.submit(execute)
    return Job(folder,ev)
