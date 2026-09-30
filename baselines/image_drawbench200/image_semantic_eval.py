#!/usr/bin/env python3
"""Offline ImageReward v1.0 and OpenAI CLIP ViT-L/14, 100x cosine."""
import argparse,csv,datetime,hashlib,json,os,statistics,sys
from pathlib import Path
import torch,clip
from PIL import Image
from image_supervisor import ROOT,FOLDERS,audit_arm
sys.path.insert(0,str(ROOT/'EVAL_DEPS'))
import ImageReward
MODEL=ROOT/'EVAL_MODELS/ImageReward/ImageReward.pt'
CONFIG=ROOT/'EVAL_MODELS/ImageReward/med_config.json'
CLIP=Path('/root/.cache/vbench/clip_model/ViT-L-14.pt')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['FLUX','SD35'],required=True);a=ap.parse_args()
 for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'):
  if os.environ.get(k)!='1':raise RuntimeError('Must score offline: '+k)
 if not MODEL.is_file() or not CONFIG.is_file() or not CLIP.is_file():raise RuntimeError('Offline scoring model absent')
 root=ROOT/'EVALUATION'/a.backbone/'SEMANTIC';root.mkdir(parents=True,exist_ok=True)
 torch.set_grad_enabled(False)
 reward=ImageReward.load(str(MODEL),device='cuda:0',med_config=str(CONFIG))
 clip_model,preprocess=clip.load(str(CLIP),device='cuda:0',jit=False);clip_model.eval()
 texts={}
 prompts=json.loads((ROOT/'FREEZE.json').read_text())['prompts_in_original_order']
 with torch.no_grad():
  for i,prompt in enumerate(prompts):
   txt=clip.tokenize([prompt],truncate=True).to('cuda:0')
   f=clip_model.encode_text(txt).float();texts[i]=f/f.norm(dim=-1,keepdim=True)
 for arm,folder in FOLDERS.items():
  audit=audit_arm(a.backbone,arm,200)
  if audit['status']!='PASS':raise RuntimeError('Generation incomplete '+arm)
  aggpath=root/f'{arm}_AGGREGATE.json'
  if aggpath.exists():
   old=json.loads(aggpath.read_text())
   if old.get('status')=='PASS' and old.get('count')==200:print('reused',arm,flush=True);continue
   raise RuntimeError('Semantic aggregate collision')
  rows=[]
  for i,prompt in enumerate(prompts):
   image=ROOT/a.backbone/folder/f'{i:04d}/image.png';stats=json.loads(image.with_name('stats.json').read_text())
   if sha(image)!=stats['image_sha256'] or stats['prompt']!=prompt:raise RuntimeError('Identity mismatch')
   score=float(reward.score(prompt,str(image)))
   with torch.no_grad():
    im=preprocess(Image.open(image).convert('RGB')).unsqueeze(0).to('cuda:0')
    emb=clip_model.encode_image(im).float();emb=emb/emb.norm(dim=-1,keepdim=True)
    cos=float((emb*texts[i]).sum().item())
   rows.append({'canonical_prompt_index':i,'image_reward':score,'clip_score_100cosine':100*cos,'image_sha256':stats['image_sha256'],'prompt':prompt})
   if (i+1)%25==0:print(a.backbone,arm,'semantic',i+1,flush=True)
  agg={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'backbone':a.backbone,'arm':arm,'count':200,'image_reward_mean':statistics.mean(x['image_reward'] for x in rows),'clip_score_mean':statistics.mean(x['clip_score_100cosine'] for x in rows),'image_reward_model':'ImageReward-v1.0','image_reward_sha256':sha(MODEL),'clip_model':'OpenAI CLIP ViT-L/14','clip_sha256':sha(CLIP),'clip_display_formula':'100 * cosine(normalized image embedding, normalized prompt embedding)','paired':rows}
  aggpath.write_text(json.dumps(agg,indent=2)+'\n')
  with (root/f'{arm}_PER_IMAGE.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  print(json.dumps({'arm':arm,'image_reward':agg['image_reward_mean'],'clip_score':agg['clip_score_mean']}),flush=True)
if __name__=='__main__':main()
