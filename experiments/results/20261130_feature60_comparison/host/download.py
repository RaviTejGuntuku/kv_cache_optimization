import sys
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
models = [('Qwen/Qwen3-8B','b968826d9c46dd6066d109eabc6255188de91218'),('Qwen/Qwen3-14B','40c069824f4251a91eefaf281ebe4c544efd3e18')] if sys.argv[1]=='a' else [('mistralai/Mistral-7B-Instruct-v0.3','c170c708c41dac9275d15a8fff4eca08d52bab71'),('mistralai/Mistral-Nemo-Instruct-2407','04d8a90549d23fc6bd7f642064003592df51e9b3')]
def download(pair):
    name,revision=pair
    print('DOWNLOAD_START',name,flush=True)
    path=snapshot_download(name,revision=revision,ignore_patterns=['*.bin','*.pt','*.pth','original/*','consolidated*'],max_workers=8)
    tok=AutoTokenizer.from_pretrained(name,revision=revision)
    print('DOWNLOAD_READY',name,path,len(tok),flush=True)
for pair in models: download(pair)
