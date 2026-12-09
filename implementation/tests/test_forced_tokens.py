"""Actual native matcher tests; no model or GPU needed."""
import unittest
import xgrammar as xgr
import llguidance
from implementation.forced_tokens import xgrammar_span, llguidance_span, encode_forced_text


class ByteTokenizer:
    eos_token_id = 256
    bos_token_id = None
    tokens = [bytes([i]) for i in range(256)] + [b'<eos>', b'abc', b'end']
    special_token_ids = [256]

    def __call__(self, text):
        data = text.encode() if isinstance(text, str) else text
        # Actual multi-byte tokens exercise forced batches beyond character IDs.
        out = []
        while data:
            for token in (257, 258):
                if data.startswith(self.tokens[token]):
                    out.append(token); data=data[len(self.tokens[token]):]; break
            else:
                out.append(data[0]); data=data[1:]
        return out


class ForcedTokenTests(unittest.TestCase):
    def test_sentencepiece_prefix_preserves_exact_forced_bytes(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return {'co':[0], '\nco':[1,2,3]}[text]
        vocab=[b' co',b' ',b'\n',b'co']
        ids=encode_forced_text(Tokenizer(), 'co', vocab)
        self.assertEqual(ids,[3])
        self.assertEqual(b''.join(vocab[i] for i in ids), b'co')

    def setUp(self):
        self.raw = ByteTokenizer()
        self.xinfo = xgr.TokenizerInfo(self.raw.tokens, stop_token_ids=[256])
        self.compiler = xgr.GrammarCompiler(self.xinfo, max_threads=1)
        self.llinfo = llguidance.LLTokenizer(llguidance.TokenizerWrapper(self.raw))

    def xmatcher(self, regex):
        return xgr.GrammarMatcher(self.compiler.compile_regex(regex))

    def lmatcher(self, regex):
        return llguidance.LLMatcher(self.llinfo, llguidance.LLMatcher.grammar_from_regex(regex))

    def propose(self, backend, matcher):
        if backend == 'xgrammar':
            return xgrammar_span(matcher,self.raw,self.raw.tokens,{256})
        return llguidance_span(matcher,self.llinfo,{256})

    def accept(self, backend, matcher, ids):
        for token in ids:
            self.assertTrue(matcher.accept_token(token) if backend=='xgrammar' else matcher.consume_token(token))

    def test_forced_prefix_choice_suffix_and_stop(self):
        for backend, create in [('xgrammar',self.xmatcher),('llguidance',self.lmatcher)]:
            with self.subTest(backend=backend):
                matcher=create('abc[xy]end')
                first=self.propose(backend,matcher)
                self.assertEqual(first.data,b'abc')
                self.assertEqual(first.token_ids,(257,))
                self.assertEqual(self.propose(backend,matcher),first) # live state untouched
                self.accept(backend,matcher,first.token_ids)
                self.assertFalse(self.propose(backend,matcher).token_ids) # semantic fork
                self.accept(backend,matcher,[ord('x')])
                last=self.propose(backend,matcher)
                self.assertEqual(last.data,b'end')
                self.accept(backend,matcher,last.token_ids)
                self.assertFalse(self.propose(backend,matcher).token_ids)
                self.accept(backend,matcher,[256]) # stop remains a separate decision
                self.assertFalse(self.propose(backend,matcher).token_ids)

    def test_accepting_prefix_not_forced_to_longer_alternative(self):
        for backend, create in [('xgrammar',self.xmatcher),('llguidance',self.lmatcher)]:
            matcher=create('a(bc)?')
            self.accept(backend,matcher,[97])
            self.assertFalse(self.propose(backend,matcher).token_ids)
            self.accept(backend,matcher,[256])

    def test_non_ascii_bytes_round_trip(self):
        for backend, create in [('xgrammar',self.xmatcher),('llguidance',self.lmatcher)]:
            matcher=create('é[xy]')
            span=self.propose(backend,matcher)
            self.assertEqual(span.data,'é'.encode())
            self.accept(backend,matcher,span.token_ids)
            self.accept(backend,matcher,[120,256])

    def test_xgrammar_bad_encoder_does_not_mutate_or_insert(self):
        matcher=self.xmatcher('abc[xy]')
        span=xgrammar_span(matcher,lambda text:[ord('z')],self.raw.tokens,{256})
        self.assertFalse(span.token_ids)
        self.assertEqual(self.propose('xgrammar',matcher).data,b'abc')

    def test_partial_utf8_token_seam(self):
        for backend, create in [('xgrammar',self.xmatcher),('llguidance',self.lmatcher)]:
            matcher=create('é[xy]')
            self.accept(backend,matcher,[195])
            span=self.propose(backend,matcher)
            if backend=='xgrammar':
                self.assertFalse(span.token_ids) # str API cannot express this suffix
                self.accept(backend,matcher,[169])
            else:
                self.assertEqual(span.token_ids,(169,))
                self.accept(backend,matcher,span.token_ids)
            self.accept(backend,matcher,[120,256])

    def test_append_tokens_preserves_existing_prefix(self):
        # Whole-string encoding would merge abc, but the already sampled a
        # remains committed. Append bc exactly; never retokenize the prefix.
        for backend, create in [('xgrammar',self.xmatcher),('llguidance',self.lmatcher)]:
            matcher=create('abc[xy]')
            self.accept(backend,matcher,[97])
            span=self.propose(backend,matcher)
            self.assertEqual(span.data,b'bc')
            self.assertEqual(span.token_ids,(98,99))
            self.accept(backend,matcher,span.token_ids)
            self.accept(backend,matcher,[121,256])

    def test_xgrammar_special_tokens_rejected(self):
        matcher=self.xmatcher('abc')
        with self.assertRaisesRegex(ValueError,'STOP_TOKEN'):
            xgrammar_span(matcher,lambda text:[256],self.raw.tokens,{256})


if __name__=='__main__':unittest.main()
