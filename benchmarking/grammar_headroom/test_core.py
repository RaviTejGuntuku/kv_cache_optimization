import json
import time
import unittest
from types import SimpleNamespace
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM
from transformers.cache_utils import DynamicCache
from benchmarking.grammar_headroom.engine import EvictionEngine
from benchmarking.grammar_headroom.parser import annotate

class CoreTests(unittest.TestCase):
    def test_parser_prefixes(self):
        for obj in [{'a':[1,True,None,{'b':'hi\\\"\n☃'}]},[],{},'test',-1.2e20]:
            s=json.dumps(obj)
            self.assertEqual(annotate(s)['parse_status'],'complete')
            for i in range(len(s)):
                self.assertNotEqual(annotate(s[:i])['parse_status'],'dead',s[:i])
        for s in ['{"a":}', '[1,]', '{x:1}', '01', '"a\n"','{"a":1}x','truee']:
            self.assertEqual(annotate(s)['parse_status'],'dead',s)
        for s in ['-', '1e+', '"\\u00', '{"a":']:
            self.assertEqual(annotate(s)['parse_status'],'viable_incomplete',s)

    def model(self):
        torch.manual_seed(3)
        c=Qwen3Config(vocab_size=40,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)
        c._attn_implementation='sdpa'
        return Qwen3ForCausalLM(c).eval()

    def test_zero_eviction_equivalence(self):
        m=self.model();ids=torch.tensor([[1,2,3,4,5,6]])
        with torch.no_grad():expected=m.generate(ids,max_new_tokens=4,do_sample=False,eos_token_id=None,pad_token_id=0)[0,6:].tolist()
        for policy in ['full_kv','fifo','random','h2o']:
            e=EvictionEngine(m,policy,100,17)
            result,steps,finish=e.generate(ids,4,time.time()+60,[])
            self.assertEqual(result,expected)
            self.assertTrue(all(not s['evictions'] for s in steps))

    def test_unbounded_output_retains_bounded_kv(self):
        m=self.model();m.config.max_position_embeddings=20
        ids=torch.tensor([[1,2,3,4,5,6]])
        for policy in ['fifo','random','h2o']:
            e=EvictionEngine(m,policy,4,17)
            result,steps,finish=e.generate(ids,None,time.time()+60,[])
            self.assertEqual(len(result),14)
            self.assertGreater(len(result),e.capacity)
            self.assertEqual(finish,'position_limit')
            self.assertTrue(all(s['retained_kv_bytes']==2*2*2*4*8*4 for s in steps))

    def test_llama_zero_eviction_and_original_positions(self):
        torch.manual_seed(3)
        config=LlamaConfig(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64)
        config._attn_implementation='sdpa'
        model=LlamaForCausalLM(config).eval()
        ids=torch.tensor([[1,2,3,4,5,6,7,8]])
        with torch.no_grad():
            expected=model.generate(ids,max_new_tokens=4,do_sample=False,eos_token_id=None,pad_token_id=0)[0,8:].tolist()
        result,_,_=EvictionEngine(model,'full_kv').generate(ids,4,time.time()+60,[])
        self.assertEqual(result,expected)
        for policy in ['fifo','h2o']:
            engine=EvictionEngine(model,policy,retention=.5)
            result,steps,_=engine.generate(ids,4,time.time()+60,[])
            self.assertEqual(len(result),4)
            self.assertTrue(steps[0]['evictions'])
            for pos in engine.positions.values():self.assertTrue(torch.all(pos[:,-1]==11))

    def test_mistral_full_attention_eviction(self):
        config=MistralConfig(vocab_size=40,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
            max_position_embeddings=64,sliding_window=None)
        config._attn_implementation='sdpa'
        model=MistralForCausalLM(config).eval()
        ids=torch.tensor([[1,2,3,4,5,6,7,8]])
        with torch.no_grad():
            expected=model.generate(ids,max_new_tokens=4,do_sample=False,eos_token_id=None,pad_token_id=0)[0,8:].tolist()
        result,_,_=EvictionEngine(model,'full_kv').generate(ids,4,time.time()+60,[])
        self.assertEqual(result,expected)
        for policy in ['fifo','h2o']:
            result,steps,_=EvictionEngine(model,policy,retention=.5).generate(ids,4,time.time()+60,[])
            self.assertEqual(len(result),4)
            self.assertTrue(steps[0]['evictions'])

    def test_fractional_budget_and_streaming_interrupt(self):
        m=self.model();ids=torch.tensor([[1,2,3,4,5,6,7,8]])
        for policy in ['fifo','h2o']:
            seen=[]
            e=EvictionEngine(m,policy,retention=.5)
            output,steps,finish=e.generate(ids,None,time.time()+60,[],
                progress=lambda tokens,step:seen.append((list(tokens),step)),
                should_stop=lambda:len(seen)>=4,collect_steps=False)
            self.assertEqual(finish,'user_stop')
            self.assertEqual(len(output),3)
            self.assertEqual(steps,[])
            for tokens,step in seen:
                full_bytes=(8+len(tokens))*2*2*2*8*4
                self.assertLessEqual(step['retained_kv_bytes']+step['metadata_bytes'],full_bytes*.5)
            self.assertTrue(seen[0][1]['evictions'])

    def test_attention_scores(self):
        m=self.model();e=EvictionEngine(m,'h2o',4)
        e.native_attention=lambda *a,**kw:(None,None)
        q=torch.randn(1,4,6,8);k=torch.randn(1,2,6,8);v=torch.randn_like(k)
        e.logical_positions=torch.arange(6)
        e.attention(SimpleNamespace(layer_idx=0),q,k,v,None,scaling=8**-.5)
        dense=(q@k.repeat_interleave(2,1).transpose(-1,-2))*8**-.5
        dense.masked_fill_(torch.ones(6,6,dtype=torch.bool).triu(1),-torch.inf)
        expected=dense.softmax(-1).reshape(1,2,2,6,6).sum((0,2,3))
        torch.testing.assert_close(e.scores[0],expected)

    def test_eviction_positions_and_bytes(self):
        m=self.model();ids=torch.tensor([[1,2,3,4,5,6]])
        for policy in ['fifo','random','h2o']:
            e=EvictionEngine(m,policy,4,17)
            _,steps,_=e.generate(ids,4,time.time()+60,[])
            self.assertTrue(steps[0]['evictions'])
            for s in steps:self.assertEqual(s['retained_kv_bytes'],2*2*2*4*8*4)
            for positions in e.positions.values():
                self.assertTrue(torch.equal(positions[:,-2:],torch.tensor([[8,9],[8,9]])))
                self.assertTrue(torch.all(positions[:,1:]>positions[:,:-1]))
            evicted=sum(len(x['positions']) for s in steps for x in s['evictions'])
            self.assertEqual(evicted,(10-4)*2*2)
            if policy=='fifo':
                for positions in e.positions.values():
                    self.assertTrue(torch.equal(positions,torch.tensor([[6,7,8,9],[6,7,8,9]])))

    def test_h2o_ties_prefer_newer(self):
        m=self.model();e=EvictionEngine(m,'h2o',4)
        layer=SimpleNamespace(keys=torch.zeros(1,2,6,8),values=torch.zeros(1,2,6,8))
        e.positions[0]=torch.arange(6).expand(2,-1)
        e.scores[0]=torch.ones(2,6)
        e.prune(SimpleNamespace(layers=[layer]))
        self.assertEqual(e.positions[0].tolist(),[[2,3,4,5],[2,3,4,5]])

if __name__=='__main__':unittest.main()
