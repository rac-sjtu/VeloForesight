#!/usr/bin/env python3
"""Matched single-GPU 10-prompt x 3-round generation-only timing."""
import argparse,csv,datetime,hashlib,json,os,statistics,types
from pathlib import Path
import torch
from image_generate import ROOT,FREEZE,load_pipe,Instrument,install,run_one
class FullController:
 def __init__(self,transformer):
  self.transformer=transformer;self.original=transformer.forward;self.reset()
  def wrapped(model,*args,**kwargs):
   i=self.step;out=self.original(*args,**kwargs);self.actual.append(i);self.step+=1;return out
  transformer.forward=types.MethodType(wrapped,transformer)
 def reset(self):self.step=0;self.actual=[]
 def audit(self):
  if self.step!=50 or self.actual!=list(range(50)):raise RuntimeError('Full50 trace failed')
  return {'outer_transformer_calls':50,'physical_transformer_forwards':50,'full_refresh_indices':self.actual,'full_refresh_count':50,'cached_predictions':0}
 def restore(self):self.transformer.forward=self.original
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['FLUX','SD35'],required=True);a=ap.parse_args()
 for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','DIFFUSERS_OFFLINE'):
  if os.environ.get(k)!='1':raise RuntimeError(k)
 root=ROOT/'BENCHMARK'/a.backbone
 if root.exists():raise RuntimeError('Benchmark output exists; no overwrite')
 root.mkdir(parents=True)
 torch.set_grad_enabled(False);pipe=load_pipe(a.backbone);inst=Instrument(pipe)
 rows=[];methods=['full50','taylor_n4','taylor_n6','vde_nfe14','vde_nfe10']
 for arm in methods:
  ctl=FullController(pipe.transformer) if arm=='full50' else install(pipe,a.backbone,arm)
  run_one(pipe,inst,ctl,a.backbone,0)
  for round_ in range(3):
   for index in range(10):
    _,seconds,trace=run_one(pipe,inst,ctl,a.backbone,index)
    rows.append({'backbone':a.backbone,'arm':arm,'round':round_,'canonical_prompt_index':index,'runtime_seconds':seconds,'full_refresh_count':trace['full_refresh_count'],'scheduler_updates':trace['scheduler_updates'],'seed':FREEZE['backbones'][a.backbone]['seed_per_occurrence'][index],'initial_latent_sha256':trace['initial_latent_sha256'],'timesteps_sha256':trace['timesteps_sha256']})
   print(json.dumps({'arm':arm,'round':round_,'count':10}),flush=True)
  ctl.restore()
  (root/f'{arm}_PARTIAL.json').write_text(json.dumps([x for x in rows if x['arm']==arm],indent=2)+'\n')
 summary={}
 full=statistics.mean(x['runtime_seconds'] for x in rows if x['arm']=='full50')
 for arm in methods:
  subset=[x for x in rows if x['arm']==arm]
  assert len(subset)==30
  avg=statistics.mean(x['runtime_seconds'] for x in subset)
  summary[arm]={'mean_seconds':avg,'sample_count':30,'paired_indices':list(range(10)),'rounds':3,'speedup_vs_full50':full/avg}
 final={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'backbone':a.backbone,'hardware':torch.cuda.get_device_name(0),'visible_gpu_count':torch.cuda.device_count(),'protocol':'one pipeline load, one warmup per method, 3 rounds of frozen first10 prompts, CUDA event timing from before pipeline call to after decode, synchronized, no scoring or disk save','freeze_sha256':hashlib.sha256((ROOT/'FREEZE.json').read_bytes()).hexdigest(),'summary':summary,'rows':rows}
 (root/'MATCHED_10X3.json').write_text(json.dumps(final,indent=2)+'\n')
 with (root/'MATCHED_10X3.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({'status':'PASS','summary':summary}),flush=True)
if __name__=='__main__':main()
