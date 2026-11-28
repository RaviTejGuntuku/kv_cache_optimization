"""Engine-neutral bridge from observed output tokens to native local masks.

The first integration is final-answer-only, serial per worker, without speculative
rewinds. This is a correctness pilot adapter, not the optimized serving ABI.
"""
import atexit
import json
import os
import threading
import uuid
import weakref
import torch
from implementation.mask_client import MaskClient


class NativeLogits:
    def __init__(self, vocabulary_file, profiles, executable=None, mass_log=None):
        self.client=MaskClient(vocabulary_file, executable)
        self.profiles=profiles
        self.mass_log=mass_log
        self.lock=threading.RLock()
        self.closed=False
        for name,spec in profiles.items():
            result=self.client.command(op='compile',id=name,spec=spec)
            if result['status']!='compiled':
                self.close()
                raise RuntimeError(result)

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed=True
                self.client.close()

    def _cancel(self,session,generation):
        with self.lock:
            if not self.closed:
                self.client.command(op='cancel',id=session,generation=generation)

    def release(self,req):
        entry=getattr(req,'_native_schema_mask',None)
        if entry is not None:
            entry['cleanup']()
            delattr(req,'_native_schema_mask')

    def _allowed(self,req,params):
        profile=params['mask_profile']
        if profile not in self.profiles: raise ValueError('UNKNOWN_MASK_PROFILE')
        tokens=params['mask_max_tokens']
        if type(tokens) is not int or tokens<1: raise ValueError('INVALID_TOKEN_BUDGET')
        byte_limit=params.get('mask_max_value_bytes')
        if byte_limit is not None and (type(byte_limit) is not int or byte_limit<0): raise ValueError('INVALID_BYTE_BUDGET')
        signature=(profile,tokens,byte_limit)
        entry=getattr(req,'_native_schema_mask',None)
        if entry is None:
            session=uuid.uuid4().hex
            extra={} if byte_limit is None else {'max_value_bytes':byte_limit}
            state=self.client.command(op='start',id=session,domain=profile,max_tokens=tokens,**extra)
            if state['status']!='pending':
                if 'generation' in state: self._cancel(session,state['generation'])
                raise RuntimeError(('MASK_START_FAILED',state))
            try: cleanup=weakref.finalize(req,self._cancel,session,state['generation'])
            except TypeError:
                self._cancel(session,state['generation'])
                raise TypeError('Request must support weak references for cleanup')
            entry=dict(owner=self,session=session,state=state,seen=[],signature=signature,cleanup=cleanup)
            req._native_schema_mask=entry
        if entry['owner'] is not self or entry['signature']!=signature: raise ValueError('MASK_CONFIGURATION_CHANGED')
        observed=req.output_ids
        seen=entry['seen']
        if len(observed)<len(seen) or observed[:len(seen)]!=seen:
            raise ValueError('OUTPUT_PREFIX_CHANGED: speculative rewinds are unsupported')
        for token in observed[len(seen):]:
            if type(token) is not int or token<0: raise ValueError('INVALID_OUTPUT_TOKEN')
            old=entry['state']
            state=self.client.command(op='accept',id=entry['session'],token=token,
                                      position=old['position'],generation=old['generation'])
            if state['status'] not in ('pending','complete'): raise RuntimeError(('MASK_ACCEPT_FAILED',state))
            entry['state']=state
            seen.append(token)
        state=entry['state']
        if state['status']!='pending': raise RuntimeError('DECODE_AFTER_COMPLETION')
        return state['allowed']

    def __call__(self,logits,custom_param_list):
        if logits.ndim!=2 or custom_param_list is None or len(custom_param_list)!=logits.shape[0]:
            raise ValueError('LOGIT_BATCH_MISMATCH')
        with self.lock:
            if self.closed: raise RuntimeError('MASK_BACKEND_CLOSED')
            rows=[]
            for params in custom_param_list:
                req=params['__req__']
                allowed=self._allowed(req,params)
                if not allowed or min(allowed)<0 or max(allowed)>=logits.shape[1]: raise ValueError('INVALID_ALLOWED_TOKEN_IDS')
                rows.append((req,params,allowed))
            # Validate all rows before mutating model logits.
            for row,(_,_,allowed) in enumerate(rows):
                selected=logits[row,allowed]
                if torch.isnan(logits[row]).any() or torch.isposinf(logits[row]).any() or not torch.isfinite(selected).any():
                    raise ValueError('NO_FINITE_ALLOWED_LOGIT')
            for row,(req,params,allowed) in enumerate(rows):
                selected=logits[row,allowed].clone()
                if params.get('mask_record_mass',False):
                    mass=(torch.logsumexp(selected.float(),0)-torch.logsumexp(logits[row].float(),0)).exp().item()
                    req._native_schema_mask.setdefault('retained_mass',[]).append(mass)
                    if self.mass_log:
                        record=dict(request_id=getattr(req,'rid',None),decision_id=params.get('mask_decision_id'),
                                    position=req._native_schema_mask['state']['position'],retained_mass=mass)
                        with open(self.mass_log,'a') as log: log.write(json.dumps(record)+'\n')
                logits[row].fill_(-float('inf'))
                logits[row,allowed]=selected
        return logits


_worker=None
_worker_pid=None


def configured_worker():
    global _worker,_worker_pid
    pid=os.getpid()
    if _worker is None or _worker_pid!=pid:
        with open(os.environ['SCHEMA_MASK_CONFIG']) as f: config=json.load(f)
        _worker=NativeLogits(config['vocabulary_file'],config['profiles'],config.get('executable'),config.get('mass_log'))
        _worker_pid=pid
        atexit.register(_worker.close)
    return _worker
