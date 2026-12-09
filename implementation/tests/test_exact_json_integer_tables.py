import json
import unittest
from decimal import Decimal

from implementation.run_semantic_tasks import exact_json


class IntegerTableSerializationTests(unittest.TestCase):
    def test_integer_table_wire_matches_previous_elementwise_encoding(self):
        values = [0, -1, 2**128, -(2**128)] * 100
        expected = '[' + ','.join(json.dumps(x, ensure_ascii=False, allow_nan=False) for x in values) + ']'
        self.assertEqual(exact_json(values), expected)
        self.assertEqual(exact_json([]), '[]')

    def test_nested_tables_preserve_decimal_and_unicode_wire(self):
        value = {'é': [[1, 2, 3], [Decimal('1.2300'), True, None, 'é']]}
        self.assertEqual(exact_json(value), '{"\\u00e9":[[1,2,3],[1.2300,true,null,"é"]]}')


if __name__ == '__main__':
    unittest.main()
