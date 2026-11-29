import unittest
from .headroom44_model_files import select_files


class ModelFilesTests(unittest.TestCase):
    def test_consolidated_and_nested_alternatives_are_not_downloaded(self):
        sizes={'model.safetensors.index.json':1,'config.json':1,'tokenizer.model.v3':1,
               'model-1.safetensors':5,'model-2.safetensors':5,'consolidated.safetensors':10,
               'original/consolidated.safetensors':10,'original/tokenizer.model':1}
        selected=select_files(sizes,{'weight_map':{'a':'model-1.safetensors','b':'model-2.safetensors','c':'model-1.safetensors'}})
        self.assertEqual(set(selected),{'model.safetensors.index.json','config.json','tokenizer.model.v3',
                                        'model-1.safetensors','model-2.safetensors'})
        self.assertEqual(sum(sizes[n] for n in selected),13)

    def test_missing_indexed_weights_fail_before_gpu_setup(self):
        with self.assertRaisesRegex(ValueError,'missing'):
            select_files({'config.json':1},{'weight_map':{'a':'missing.safetensors'}})


if __name__=='__main__':unittest.main()
