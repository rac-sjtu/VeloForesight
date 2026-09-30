#!/usr/bin/env python3
"""Autonomous fail-closed completion after frozen image generation; no SSH needed."""
import datetime,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from image_supervisor import ROOT,FOLDERS,audit_arm
PY=sys.executable
STATUS=ROOT/'AUTO_COMPLETE_STATUS.json'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(obj):
 p=STATUS.with_suffix('.tmp');p.write_text(json.dumps(obj,indent=2)+'\n');p.replace(STATUS)
def update(state,stage,**kw):
 state.update({'status':'RUNNING','stage':stage,'updated_utc':utc(),**kw});atomic(state);print(utc(),stage,flush=True)
def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False
def wait_supervisor(path,stage,state,pidpath=None):
 while True:
  if path.is_file():
   d=json.loads(path.read_text());status=d.get('status')
   if status=='COMPLETE':update(state,stage+'_PASS');return
   if status=='FAILED':raise RuntimeError(str(path)+' FAILED: '+str(d.get('arms'))[:300])
  if pidpath is not None and pidpath.is_file() and not alive(int(pidpath.read_text().strip())):raise RuntimeError(stage+' process died without COMPLETE')
  time.sleep(30)
def run(state,stage,args,gpu=0,extra=None):
 update(state,stage+'_RUNNING',command=args)
 env=os.environ.copy();env.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','DIFFUSERS_OFFLINE':'1','CUDA_VISIBLE_DEVICES':str(gpu),'PYTHONUNBUFFERED':'1'})
 if extra:env.update(extra)
 log=ROOT/(stage+'.log')
 with log.open('a') as f:result=subprocess.run(args,env=env,cwd=str(ROOT),stdout=f,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError(f'{stage} failed ({result.returncode}), log={log}')
 update(state,stage+'_PASS',log=str(log))
def main():
 with (ROOT/'AUTO_COMPLETE.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  state={'status':'RUNNING','started_utc':utc(),'pid':os.getpid(),'freeze_sha256':hashlib.sha256((ROOT/'FREEZE.json').read_bytes()).hexdigest(),'history':[]}
  try:
   update(state,'WAIT_SD35_GENERATION')
   wait_supervisor(ROOT/'SD35_SUPERVISOR_STATUS.json','SD35_GENERATION',state,ROOT/'SD35_SUPERVISOR.pid')
   run(state,'SD35_FIDELITY',[PY,str(ROOT/'image_fidelity_eval.py'),'--backbone','SD35'])
   run(state,'SD35_MATCHED_TIMING',[PY,str(ROOT/'image_benchmark.py'),'--backbone','SD35'])
   update(state,'WAIT_FLUX_DOWNLOAD')
   flux=ROOT/'MODELS/FLUX_DOWNLOAD_MANIFEST.json';pidpath=ROOT/'MODELS/FLUX_DOWNLOAD.pid'
   while True:
    if flux.is_file():
     x=json.loads(flux.read_text())
     if x.get('status')!='PASS' or x.get('downloaded_bytes',0)<33000000000:raise RuntimeError('FLUX model manifest invalid')
     old=json.loads((ROOT/'PROVENANCE/FLUX_ORIGINAL/manifests/FLUX_MODEL_DOWNLOAD_MANIFEST.json').read_text())
     pairs=lambda v:{z['path']:(z['bytes'],z['sha256']) for z in v['files']}
     if x.get('revision')!=old.get('revision') or pairs(x)!=pairs(old):raise RuntimeError('FLUX model differs from frozen original SHA256 manifest')
     break
    if not alive(int(pidpath.read_text().strip())):raise RuntimeError('FLUX downloader died before PASS')
    time.sleep(30)
   update(state,'FLUX_DOWNLOAD_PASS')
   for arm in ('vde_nfe14','taylor_n4'):
    gate=ROOT/'PROTOCOL_GATES'/f'FLUX_{arm}_NO_CACHE_IDENTITY.json'
    if not gate.exists():run(state,'FLUX_'+arm+'_IDENTITY',[PY,str(ROOT/'image_generate.py'),'--backbone','FLUX','--arm',arm,'--start','0','--stop','1','--identity'])
    if json.loads(gate.read_text()).get('status')!='PASS':raise RuntimeError('FLUX identity gate failed '+arm)
   for source,target in [('FLUX_taylor_n4_NO_CACHE_IDENTITY.json','FLUX_taylor_n6_NO_CACHE_IDENTITY.json'),('FLUX_vde_nfe14_NO_CACHE_IDENTITY.json','FLUX_vde_nfe10_NO_CACHE_IDENTITY.json')]:
    p=ROOT/'PROTOCOL_GATES'/target
    if not p.exists():
     x=json.loads((ROOT/'PROTOCOL_GATES'/source).read_text());x['arm']=target.split('_NO_CACHE')[0][5:];x['derived_from']=str(ROOT/'PROTOCOL_GATES'/source);x['derivation']='Same no-cache adapter, Taylor N=1 or VDE all50, independent of formal budget.';p.write_text(json.dumps(x,indent=2)+'\n')
   for arm in FOLDERS:
    check=audit_arm('FLUX',arm,2)
    if check['status']!='PASS':
     run(state,'FLUX_'+arm+'_SMOKE',[PY,str(ROOT/'image_generate.py'),'--backbone','FLUX','--arm',arm,'--start','0','--stop','2'])
     check=audit_arm('FLUX',arm,2)
     if check['status']!='PASS':raise RuntimeError('FLUX smoke invalid '+arm+' '+str(check))
   update(state,'FLUX_FOUR_ARM_SMOKE_PASS')
   if not (ROOT/'FLUX_SUPERVISOR_STATUS.json').exists():
    log=open(ROOT/'FLUX_SUPERVISOR.log','a')
    env=os.environ.copy();env.update({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','DIFFUSERS_OFFLINE':'1','PYTHONUNBUFFERED':'1'})
    p=subprocess.Popen([PY,str(ROOT/'image_supervisor.py'),'--backbone','FLUX'],cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (ROOT/'FLUX_SUPERVISOR.pid').write_text(str(p.pid)+'\n')
   update(state,'WAIT_FLUX_GENERATION')
   wait_supervisor(ROOT/'FLUX_SUPERVISOR_STATUS.json','FLUX_GENERATION',state,ROOT/'FLUX_SUPERVISOR.pid')
   run(state,'FLUX_FIDELITY',[PY,str(ROOT/'image_fidelity_eval.py'),'--backbone','FLUX'])
   run(state,'FLUX_MATCHED_TIMING',[PY,str(ROOT/'image_benchmark.py'),'--backbone','FLUX'])
   update(state,'WAIT_SEMANTIC_MODELS')
   receipt=ROOT/'EVAL_MODELS/EVAL_MODELS_PREFETCH_COMPLETE.json';prefetch=ROOT/'EVAL_MODELS_PARALLEL.pid'
   while not receipt.is_file():
    if not alive(int(prefetch.read_text().strip())):raise RuntimeError('ImageReward prefetch failed; model unavailable')
    time.sleep(30)
   if json.loads(receipt.read_text()).get('status')!='PASS':raise RuntimeError('Semantic model receipt nonpass')
   for backbone in ('SD35','FLUX'):
    run(state,backbone+'_SEMANTIC',[PY,str(ROOT/'image_semantic_eval.py'),'--backbone',backbone],extra={'PYTHONPATH':str(ROOT/'EVAL_DEPS'),'HF_HOME':str(ROOT/'EVAL_MODELS/HF_CACHE')})
   run(state,'FINAL_EIGHT_ROW_AGGREGATE',[PY,str(ROOT/'image_aggregate.py')])
   state.update({'status':'COMPLETE','stage':'COMPLETE','finished_utc':utc()});atomic(state)
  except Exception as e:
   state.update({'status':'FAILED','error':repr(e),'failed_utc':utc()});atomic(state);raise
if __name__=='__main__':main()
