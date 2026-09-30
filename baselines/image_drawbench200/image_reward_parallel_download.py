#!/usr/bin/env python3
"""Resume-safe range transfer of the public ImageReward model, SHA256-gated."""
import concurrent.futures,datetime,hashlib,json,os,re,shutil,time
from pathlib import Path
import requests
from huggingface_hub import snapshot_download
ROOT=Path('/root/autodl-tmp/IMAGE_BASELINES_DRAWBENCH200')
URL='https://hf-mirror.com/THUDM/ImageReward/resolve/main/ImageReward.pt'
SIZE=1786880927
SHA='d71dc8d4912bc633c06ab8ef1ef6a81e8199d4369f14b47b29baf1d19de561f6'
COUNT=6
TARGET=ROOT/'EVAL_MODELS/ImageReward/ImageReward.pt'
PARTS=ROOT/'EVAL_MODELS/ImageReward/parallel_parts'
PARTS.mkdir(parents=True,exist_ok=True)
chunk=(SIZE+COUNT-1)//COUNT
old=list((ROOT/'EVAL_MODELS/ImageReward/.cache/huggingface/download').glob('*.incomplete'))
first=PARTS/'00.part'
if old and not first.exists() and 0<old[0].stat().st_size<chunk:
 shutil.copyfile(old[0],first)
 print('reused_prefix_bytes',first.stat().st_size,flush=True)
def download(k):
 start=k*chunk;end=min(SIZE-1,(k+1)*chunk-1);p=PARTS/f'{k:02d}.part';expected=end-start+1
 for attempt in range(80):
  done=p.stat().st_size if p.exists() else 0
  if done==expected:return (k,expected)
  if done>expected:raise RuntimeError(f'part{k} oversized')
  lo=start+done
  try:
   response=requests.get(URL,headers={'Range':f'bytes={lo}-{end}'},stream=True,timeout=(10,120))
   cr=response.headers.get('Content-Range','')
   if response.status_code!=206 or not cr.startswith(f'bytes {lo}-{end}/'):raise RuntimeError(f'part{k} HTTP {response.status_code} range {cr}')
   with p.open('ab') as f:
    for data in response.iter_content(chunk_size=4*1024*1024):
     if data:f.write(data)
   response.close()
   if p.stat().st_size==expected:print('part_complete',k,expected,flush=True);return(k,expected)
   print('part_incomplete',k,p.stat().st_size,expected,flush=True)
  except Exception as e:
   print('retry',k,attempt,type(e).__name__,str(e)[:90],flush=True)
   time.sleep(min(15,1+attempt//5))
 raise RuntimeError(f'part{k} exhausted retries')
with concurrent.futures.ThreadPoolExecutor(max_workers=COUNT) as pool:
 print('all_parts',list(pool.map(download,range(COUNT))),flush=True)
tmp=ROOT/'EVAL_MODELS/ImageReward/ImageReward.pt.assembling'
if tmp.exists():raise RuntimeError('assembly collision')
h=hashlib.sha256()
with tmp.open('xb') as out:
 for k in range(COUNT):
  with (PARTS/f'{k:02d}.part').open('rb') as f:
   for data in iter(lambda:f.read(8*1024*1024),b''):
    out.write(data);h.update(data)
if tmp.stat().st_size!=SIZE or h.hexdigest()!=SHA:raise RuntimeError('final checksum mismatch')
if TARGET.exists():
 if TARGET.stat().st_size!=SIZE or hashlib.sha256(TARGET.read_bytes()).hexdigest()!=SHA:raise RuntimeError('target collision')
else:tmp.rename(TARGET)
os.environ['HF_ENDPOINT']='https://hf-mirror.com';os.environ['HF_HOME']=str(ROOT/'EVAL_MODELS/HF_CACHE')
bert=snapshot_download('bert-base-uncased',allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json'])
receipt={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'model':'THUDM/ImageReward/ImageReward.pt','model_bytes':SIZE,'sha256':SHA,'target':str(TARGET),'bert_tokenizer_snapshot':bert,'bert_required_files':['vocab.txt','tokenizer_config.json'],'range_parts':COUNT}
for name in receipt['bert_required_files']:
 if not (Path(bert)/name).is_file():raise RuntimeError('BERT tokenizer missing '+name)
(ROOT/'EVAL_MODELS/EVAL_MODELS_PREFETCH_COMPLETE.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('PREFETCH_PASS',flush=True)
