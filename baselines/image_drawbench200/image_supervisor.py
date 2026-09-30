#!/usr/bin/env python3
"""Host-side autonomous DrawBench generator; one owner and disjoint GPU slots."""
import argparse,datetime,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FOLDERS={'taylor_n4':'TaylorSeer_N4','taylor_n6':'TaylorSeer_N6','vde_nfe14':'VDE_VF_anchor_NFE14','vde_nfe10':'VDE_VF_anchor_NFE10'}
EXPECTED={'taylor_n4':16,'taylor_n6':12,'vde_nfe14':14,'vde_nfe10':10}
SLOTS={'SD35':{0:['taylor_n4'],1:['taylor_n6'],2:['vde_nfe14','vde_nfe10']},'FLUX':{0:['taylor_n4'],1:['taylor_n6'],2:['vde_nfe14','vde_nfe10']}}
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,obj):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def audit_arm(backbone,arm,count):
 base=ROOT/backbone/FOLDERS[arm];issues=[];latents={};grids=set()
 for i in range(count):
  d=base/f'{i:04d}';p=d/'image.png';m=d/'stats.json'
  if not p.is_file() or not m.is_file():issues.append(f'missing {i}');continue
  try:
   x=json.loads(m.read_text());t=x['trace']
   if x['canonical_prompt_index']!=i or x['image_sha256']!=sha(p) or t['full_refresh_count']!=EXPECTED[arm] or t['scheduler_updates']!=50 or t['outer_transformer_calls']!=50:issues.append(f'invalid {i}')
   latents[i]=t['initial_latent_sha256'];grids.add((t['timesteps_sha256'],t['sigmas_sha256']))
  except Exception as e:issues.append(f'exception {i}: {e}')
 extras=[p.name for p in base.iterdir() if p.is_dir() and p.name.isdigit() and int(p.name)>=count] if base.exists() else []
 if extras:issues.append('unexpected indices '+','.join(extras[:10]))
 if len(grids)>1:issues.append('scheduler grid mismatch')
 if len(set(latents.values()))>1:issues.append('latent hash mismatch among fixed-seed prompts')
 return {'status':'PASS' if not issues else 'FAIL','count':len(latents),'target':count,'issues':issues[:30],'scheduler_grid_count':len(grids)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['SD35','FLUX'],required=True);a=ap.parse_args()
 lockpath=ROOT/f'{a.backbone}_SUPERVISOR.lock';lock=open(lockpath,'w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 freeze=ROOT/'FREEZE.json';assert freeze.is_file()
 source=ROOT/'SOURCE/SOURCE_SHA_AUDIT.json';assert json.loads(source.read_text())['status']=='PASS'
 model=ROOT/'MODELS'/a.backbone
 if not (model/'model_index.json').is_file():raise RuntimeError('Model unavailable')
 if a.backbone=='FLUX' and not (ROOT/'MODELS/FLUX_DOWNLOAD_MANIFEST.json').is_file():raise RuntimeError('FLUX download manifest absent')
 statuspath=ROOT/f'{a.backbone}_SUPERVISOR_STATUS.json'
 status={'status':'RUNNING','started_utc':utc(),'backbone':a.backbone,'supervisor_pid':os.getpid(),'freeze_sha256':sha(freeze),'source_audit_sha256':sha(source),'slots':{},'arms':{}}
 for arm in FOLDERS:
  gate=ROOT/'PROTOCOL_GATES'/f'{a.backbone}_{arm}_NO_CACHE_IDENTITY.json'
  if not gate.is_file() or json.loads(gate.read_text()).get('status')!='PASS':raise RuntimeError('Identity gate missing '+arm)
  first=audit_arm(a.backbone,arm,2)
  if first['status']!='PASS':raise RuntimeError('Smoke gate invalid '+arm+' '+str(first))
  status['arms'][arm]={'state':'QUEUED','smoke':first}
 atomic(statuspath,status)
 active={};next_at={gpu:0 for gpu in SLOTS[a.backbone]}
 while True:
  changed=False
  for gpu,queue in SLOTS[a.backbone].items():
   if gpu in active:
    arm,proc,loghandle=active[gpu];code=proc.poll()
    if code is None:continue
    loghandle.close();del active[gpu];changed=True
    audit=audit_arm(a.backbone,arm,200)
    status['arms'][arm]={'state':'COMPLETE' if code==0 and audit['status']=='PASS' else 'FAILED','exit_code':code,'final_audit':audit,'finished_utc':utc()}
    if code==0 and audit['status']=='PASS':
     receipt=ROOT/a.backbone/FOLDERS[arm]/'FULL200_COMPLETE.json'
     if receipt.exists():raise RuntimeError('Completion receipt collision '+str(receipt))
     receipt.write_text(json.dumps({'status':'PASS','backbone':a.backbone,'arm':arm,'count':200,'utc':utc(),'freeze_sha256':sha(freeze),'audit':audit},indent=2)+'\n')
    else:
     status['slots'][str(gpu)]={'state':'FAILED','arm':arm};next_at[gpu]=len(queue)
   if gpu not in active and next_at[gpu]<len(queue):
    arm=queue[next_at[gpu]];next_at[gpu]+=1
    env=os.environ.copy();env.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','DIFFUSERS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONUNBUFFERED':'1'})
    logpath=ROOT/f'{a.backbone}_{arm}_FORMAL.log';loghandle=open(logpath,'a')
    args=[sys.executable,str(ROOT/'image_generate.py'),'--backbone',a.backbone,'--arm',arm,'--start','2','--stop','200']
    proc=subprocess.Popen(args,env=env,cwd=str(ROOT),stdout=loghandle,stderr=subprocess.STDOUT,start_new_session=True)
    active[gpu]=(arm,proc,loghandle);status['arms'][arm]={'state':'RUNNING','pid':proc.pid,'gpu':gpu,'launched_utc':utc(),'command':args,'log':str(logpath)};status['slots'][str(gpu)]={'state':'RUNNING','arm':arm,'pid':proc.pid};changed=True
  if changed:
   status['updated_utc']=utc();atomic(statuspath,status)
  if not active and all(next_at[g]>=len(q) for g,q in SLOTS[a.backbone].items()):break
  time.sleep(10)
 status['status']='COMPLETE' if all(x['state']=='COMPLETE' for x in status['arms'].values()) else 'FAILED';status['finished_utc']=utc();atomic(statuspath,status)
if __name__=='__main__':main()
