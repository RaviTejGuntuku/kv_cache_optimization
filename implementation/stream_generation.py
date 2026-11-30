"""Single-assistant JSON generation over the native byte frontier.

Initial correctness adapter: native token probing is intentionally explicit and
measured. This is not yet a tokenizer-linked/cached frontier implementation.
"""
import hashlib
from copy import deepcopy
import time
import torch
from implementation.json_stream import JsonStream, validate_prompt_style
from implementation.runtime_session import RuntimeSession
from implementation.schema_validation import validator_for
from benchmarking.grammar_headroom.structured_generation_session import sample


def forced_tokens(data, tokenizer, vocabulary, fallback):
    """Prefer compact encoding, preserving exact bytes including partial UTF-8."""
    try:
        ids=tokenizer.encode(data.decode('utf-8'),add_special_tokens=False)
        if all(0<=i<len(vocabulary) for i in ids) and b''.join(vocabulary[i] for i in ids)==data:
            return ids
    except UnicodeDecodeError:
        pass
    return [fallback[b] for b in data]


def generate_stream(session, artifact_path, case, vocabulary, *, measure_mass=True,
                    max_sampled_tokens=None, runtime_executable=None, observer=None, prompt_style="upstream", schema_context="include"):
    """Fresh document KV, one initial prompt, exact sampled/injected token IDs.

    Vocabulary entries are bytes, never decoded individual token strings. Empty
    entries denote noncontent tokens; only configured EOS may finish the document.
    Unsupported native operators fail explicitly before generation.
    """
    validate_prompt_style(prompt_style)
    if schema_context not in {'include', 'omit'}:
        raise ValueError('INVALID_SCHEMA_CONTEXT: ' + str(schema_context))
    if session.ids or session.calls or getattr(session,'cache',None) is not None:
        raise ValueError('STREAM_REQUIRES_FRESH_DOCUMENT_SESSION')
    vocabulary=[v if isinstance(v,bytes) else bytes(v) for v in vocabulary]
    for token in set(getattr(session.tokenizer,'all_special_ids',[])) | session.eos:
        if 0<=token<len(vocabulary):vocabulary[token]=b''
    fallback={piece[0]:i for i,piece in enumerate(vocabulary) if len(piece)==1}
    if len(fallback)!=256:
        raise ValueError('STREAM_REQUIRES_BYTE_COMPLETE_VOCABULARY')
    observe=observer or (lambda event: None)
    prompt=None; ids=[]; output=bytearray(); sampled=[]; inserted=[]; steps=[]
    events=[]; started=time.monotonic(); mask_seconds=0.;accept_seconds=0.
    session.active_phase='final'
    call=dict(phase='final',prompt_style=prompt_style,schema_context=schema_context,protocol='json-byte-stream-v1',input_ids=list(ids),
              input_text='',
              output_ids=[],sampled_ids=sampled,forced_spans=events,finish_reason=None,
              model_call_started=False)
    session.calls.append(call)
    kwargs={} if runtime_executable is None else {'executable':runtime_executable}
    result=None
    caught=None
    checkpoint_seconds=0.

    def checkpoint(kind):
        nonlocal checkpoint_seconds
        callback=getattr(session,'checkpoint',None)
        if callback is None:
            return
        before=time.monotonic()
        snapshot=dict(call,checkpoint_kind=kind,output_bytes_hex=bytes(output).hex(),
            sampled_tokens=len(sampled),inserted_tokens=len(inserted),
            mask_metrics=dict(enabled=measure_mass,steps=len(steps),per_step=steps,
                removed_mass_sum=sum(s.get('removed_mass',0.) for s in steps)))
        try:
            callback(deepcopy(snapshot))
        finally:
            checkpoint_seconds+=time.monotonic()-before

    try:
        with RuntimeSession(artifact_path,stream=True,**kwargs) as runtime:
            event=runtime.receive()
            if event.get('status')!='need_stream_input':
                result=event
            else:
                runtime.send({'op':'register_vocabulary','vocabulary':[list(v) for v in vocabulary],
                              'eos_ids':sorted(session.eos)})
                registered=runtime.receive()
                if registered.get('status')!='stream_vocabulary':
                    raise RuntimeError('STREAM_VOCABULARY_REGISTRATION_FAILED: '+str(registered))
            if result is None:
                call['byte_fallback_completion']=dict(
                    single_byte_coverage=registered.get('single_byte_coverage'),
                    token_upper_bound=registered.get('completion_token_upper_bound'),
                    scope='Declared byte limits only; context and deadline failures remain possible')
                observe('generator_ready')
                prompt=JsonStream(session.tokenizer,case,prompt_style=prompt_style,schema_context=schema_context)
                ids=list(prompt.ids)
                call['schema_appended_to_prompt']=prompt.schema_appended
                call['context_metadata']=prompt.context_metadata
                call['input_ids']=list(ids)
                call['input_text']=session.tokenizer.decode(ids,skip_special_tokens=False)
            while result is None:
                prefix=bytes(event['prefix_bytes'])
                if not prefix.startswith(output):
                    raise RuntimeError('STREAM_PREFIX_REWRITE')
                forced=prefix[len(output):]
                if forced:
                    extra=forced_tokens(forced,session.tokenizer,vocabulary,fallback)
                    events.append(dict(after_sampled_tokens=len(sampled),token_ids=list(extra),
                                       bytes=list(forced)))
                    ids.extend(extra);inserted.extend(extra);call['output_ids'].extend(extra)
                    output.extend(forced)
                if event['can_finish'] and not event['allowed_bytes']:
                    runtime.send({'op':'finish'});result=runtime.receive()
                    call['finish_reason']='runtime_complete'
                    break
                if max_sampled_tokens is not None and len(sampled)>=max_sampled_tokens:
                    result=dict(status='error',code='DOCUMENT_TOKEN_LIMIT_EXCEEDED')
                    call['finish_reason']='token_limit';break
                # Only consult the model when a semantic choice remains.
                # Retain old IDs and prefill only newly injected deterministic spans.
                call['model_call_started']=True
                session.prefix(ids)
                session.check(len(ids)+1)
                before=time.monotonic();runtime.send({'op':'mask'});mask=runtime.receive()
                if mask.get('status')!='stream_mask':raise RuntimeError(str(mask))
                allowed=torch.tensor(mask['allowed'],dtype=torch.bool,device=session.logits.device)
                if allowed.numel()!=session.logits.numel():raise RuntimeError('STREAM_VOCABULARY_SIZE_MISMATCH')
                for token in session.eos:allowed[token]=mask['can_finish']
                if not bool(allowed.any()):raise RuntimeError('STREAM_EMPTY_TOKEN_MASK')
                logits=session.logits.clone();argmax=int(logits.argmax().item())
                metrics=dict(argmax_token=argmax,argmax_blocked=not bool(allowed[argmax]),
                    prefix_bytes=len(output),minimum_completion_bytes=event.get('minimum_completion_bytes'),
                    allowed_tokens=int(allowed.sum().item()),
                    mask_sha256=hashlib.sha256(bytes(allowed.cpu().tolist())).hexdigest())
                if measure_mass:
                    temperature=session.config.get('temperature',1.) if session.config.get('do_sample',True) else 0.
                    probabilities=torch.softmax(logits.float()/(temperature if temperature>0 else 1.),dim=-1)
                    if not bool(torch.isfinite(probabilities).all()):raise RuntimeError('NONFINITE_PREMASK_DISTRIBUTION')
                    metrics['removed_mass']=float(probabilities[~allowed].sum().item())
                logits.masked_fill_(~allowed,-float('inf'));mask_seconds+=time.monotonic()-before
                token=sample(logits,session.config);sampled.append(token);call['output_ids'].append(token)
                metrics['token']=token;steps.append(metrics)
                if token in session.eos:
                    runtime.send({'op':'finish'});result=runtime.receive();call['finish_reason']='eos';break
                piece=vocabulary[token]
                before=time.monotonic();runtime.send({'op':'accept','bytes':list(piece)});event=runtime.receive()
                accept_seconds+=time.monotonic()-before
                if event.get('status')!='need_stream_input':
                    result=event;call['finish_reason']='runtime_error';break
                ids.append(token);output.extend(piece)
                if len(sampled)%128==0:
                    checkpoint('periodic')
                    session.progress('JSON stream sampled tokens: '+str(len(sampled)),flush=True)
                session.forward([token],kind='decode')
    except Exception as error:
        caught=error
        call['finish_reason']=getattr(error,'status','runtime_failure')
        call['error']=str(error)
        raise
    finally:
        session.sync()
        call['seconds']=time.monotonic()-started
        call['sampled_tokens']=len(sampled);call['inserted_tokens']=len(inserted)
        call['mask_host_seconds']=mask_seconds;call['accept_host_seconds']=accept_seconds
        call['mask_metrics']=dict(enabled=measure_mass,steps=len(steps),per_step=steps,
            removed_mass_sum=sum(s.get('removed_mass',0.) for s in steps),
            argmax_blocked_steps=sum(s['argmax_blocked'] for s in steps))
        call['output_bytes_hex']=bytes(output).hex()
        if hasattr(session,'component_times'):
            session.component_times['mask_host_seconds']+=mask_seconds
            session.component_times['accept_host_seconds']+=accept_seconds
        try:
            checkpoint('end')
        except Exception as error:
            call['checkpoint_error']=str(error)
            if caught is None:
                raise
        finally:
            call['checkpoint_seconds']=checkpoint_seconds
            observe('generation_done')
    observe('validation_start')
    valid=validator_for(case['schema']).is_valid(result['value']) if result.get('status')=='success' else None
    if valid is False:raise AssertionError('SCHEMA_VIOLATING_STREAM_SUCCESS')
    if result.get('status')=='success' and result['json_text'].encode()!=bytes(output):
        raise AssertionError('STREAM_FINAL_WIRE_MISMATCH')
    observe('validation_done')
    return dict(result=result,schema_valid=valid,output=result.get('json_text',''),
        protocol='json-byte-stream-v1',schema_context=schema_context,
        context_metadata=prompt.context_metadata if prompt is not None else None, calls=[call],messages=prompt.messages if prompt is not None else [],
        sampled_tokens=len(sampled),inserted_tokens=len(inserted),
        mask_metrics=call['mask_metrics'],retries=0,
        completion_guarantee=None,tokenizer_linked_frontier=False)
