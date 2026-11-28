import unittest
from benchmarking.grammar_headroom.rescore_fences import strip_fences


class FenceTests(unittest.TestCase):
    def test_languages_and_delimiters(self):
        for opening, closing in [('```json', '```'), ('```JSON', '```'), ('```python', '```'), ('~~~json', '~~~'), ('````', '````')]:
            self.assertEqual(strip_fences(opening + '\n{}\n' + closing), '{}\n')

    def test_preserve_content(self):
        self.assertEqual(strip_fences('```json\n{"s":"```"}\n```'), '{"s":"```"}\n')

    def test_no_extraction_or_incomplete_repair(self):
        for text in ['Here is JSON:\n```json\n{}\n```', '```json\n{}', '```json\n{}\n~~~', '{}', '```json\n{}\n```\nMore text']:
            self.assertEqual(strip_fences(text), text)
