#!/usr/bin/env python3
"""Paired image metrics using the frozen main-table PSNR/SSIM/LPIPS formula."""
import argparse,csv,datetime,hashlib,json,statistics
from pathlib import Path
import lpips,numpy as np,torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio,structural_similarity
from image_supervisor import ROOT,FOLDERS,EXPECTED,audit_arm
PROV={'SD35':ROOT/'PROVENANCE/SD35_37583/outputs/sd35/full200_distributed','FLUX':ROOT/'PROVENANCE/FLUX_ORIGINAL/outputs/flux/full200_final'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reference(backbone,i):
 shards=PROV[backbone].glob('reference_nfe50/part*') if backbone=='FLUX' else PROV[backbone].glob('reference_nfe50*')
 candidates=[d/f'{i:04d}/image.png' for d in shards]
 good=[x for x in candidates if x.is_file()]
 if len(good)!=1:raise RuntimeError(f'reference occurrence {i}: {len(good)}')
 return good[0]
def rgb(p):return np.asarray(Image.open(p).convert('RGB'),dtype=np.float32)/255.0
def tensor(a,device):return (torch.from_numpy(a).permute(2,0,1).unsqueeze(0)*2-1).to(device)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['FLUX','SD35'],required=True);a=ap.parse_args()
 root=ROOT/'EVALUATION'/a.backbone/'FIDELITY';root.mkdir(parents=True,exist_ok=True)
 device=torch.device('cuda:0');model=lpips.LPIPS(net='alex').to(device).eval()
 rows=[]
 for arm,folder in FOLDERS.items():
  audit=audit_arm(a.backbone,arm,200)
  if audit['status']!='PASS':raise RuntimeError(f'Generation audit failed {arm}: {audit}')
  result=root/f'{arm}_AGGREGATE.json'
  if result.exists():
   old=json.loads(result.read_text())
   if old.get('status')=='PASS' and old.get('count')==200:print('reused',arm,flush=True);continue
   raise RuntimeError('Aggregate collision '+str(result))
  per=[]
  for i in range(200):
   predpath=ROOT/a.backbone/folder/f'{i:04d}/image.png';refpath=reference(a.backbone,i)
   stats=json.loads(predpath.with_name('stats.json').read_text())
   if stats['image_sha256']!=sha(predpath) or stats['reference_sha256']!=sha(refpath):raise RuntimeError(f'hash mismatch {arm} {i}')
   x=rgb(refpath);y=rgb(predpath)
   if x.shape!=y.shape or x.shape!=(1024,1024,3):raise RuntimeError('shape mismatch')
   with torch.no_grad():distance=float(model(tensor(x,device),tensor(y,device)).item())
   per.append({'canonical_prompt_index':i,'psnr':float(peak_signal_noise_ratio(x,y,data_range=1.0)),'ssim':float(structural_similarity(x,y,data_range=1.0,channel_axis=2)),'lpips':distance,'reference_sha256':stats['reference_sha256'],'image_sha256':stats['image_sha256'],'runtime_seconds':stats['runtime_seconds']})
   if (i+1)%25==0:print(a.backbone,arm,'paired',i+1,flush=True)
  agg={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'backbone':a.backbone,'arm':arm,'count':200,'psnr_mean':statistics.mean(x['psnr'] for x in per),'ssim_mean':statistics.mean(x['ssim'] for x in per),'lpips_mean':statistics.mean(x['lpips'] for x in per),'generation_latency_mean_seconds':statistics.mean(x['runtime_seconds'] for x in per),'formula_source':str(ROOT/'PROVENANCE'/('SD35_37583/scripts/evaluate_sd35_full200.py' if a.backbone=='SD35' else 'FLUX_ORIGINAL/flux_core_original/evaluate_flux_full200.py')),'lpips_model':'LPIPS AlexNet','paired':per}
  result.write_text(json.dumps(agg,indent=2)+'\n')
  with (root/f'{arm}_PER_IMAGE.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
  print(json.dumps({'arm':arm,'psnr':agg['psnr_mean'],'ssim':agg['ssim_mean'],'lpips':agg['lpips_mean']}),flush=True)
if __name__=='__main__':main()
