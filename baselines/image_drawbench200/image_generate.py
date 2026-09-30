#!/usr/bin/env python3
"""Frozen DrawBench200 image baseline generator with per-image idempotent receipts."""
import argparse,hashlib,json,os,time,types
from pathlib import Path
import numpy as np,torch
from PIL import Image
from diffusers import DiffusionPipeline
from image_methods import VDEController,FluxTaylorController,SD3TaylorController
ROOT=Path(__file__).resolve().parent
FREEZE=json.loads((ROOT/'FREEZE.json').read_text())
ARMS={'taylor_n4':('TaylorSeer',4),'taylor_n6':('TaylorSeer',6),'vde_nfe14':('VDE',14),'vde_nfe10':('VDE',10)}
OUT={'taylor_n4':'TaylorSeer_N4','taylor_n6':'TaylorSeer_N6','vde_nfe14':'VDE_VF_anchor_NFE14','vde_nfe10':'VDE_VF_anchor_NFE10'}
REVISIONS={'FLUX':'3de623fc3c33e44ffbe2bad470d0f45bccf2eb21','SD35':'ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f'}
GUIDANCE={'FLUX':3.5,'SD35':7.0}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def image_array(image):return np.asarray(image.convert('RGB'),dtype=np.uint8)
def load_pipe(backbone):
    path=ROOT/'MODELS'/backbone
    if not (path/'model_index.json').is_file():raise RuntimeError('Model missing: '+str(path))
    kw=dict(torch_dtype=torch.bfloat16,local_files_only=True,use_safetensors=True)
    if backbone=='SD35':kw['variant']='fp16'
    pipe=DiffusionPipeline.from_pretrained(str(path),**kw).to('cuda:0')
    expected={'FLUX':'FluxPipeline','SD35':'StableDiffusion3Pipeline'}[backbone]
    if pipe.__class__.__name__!=expected or pipe.scheduler.__class__.__name__!='FlowMatchEulerDiscreteScheduler':raise RuntimeError('Pipeline protocol mismatch')
    return pipe
class Instrument:
    def __init__(self,pipe):
        self.pipe=pipe;self.orig_prepare=pipe.prepare_latents;self.orig_step=pipe.scheduler.step;self.reset()
        def prepare(*args,**kwargs):
            ret=self.orig_prepare(*args,**kwargs)
            t=ret[0] if isinstance(ret,tuple) else ret
            if not torch.is_tensor(t):raise RuntimeError('Latent type')
            self.latent_sha=hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes() if t.dtype==torch.bfloat16 else t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            self.latent_shape=list(t.shape)
            return ret
        def step(*args,**kwargs):self.steps+=1;return self.orig_step(*args,**kwargs)
        pipe.prepare_latents=prepare;pipe.scheduler.step=step
    def reset(self):self.steps=0;self.latent_sha=None;self.latent_shape=None
    def receipt(self):
        if self.steps!=50 or self.latent_sha is None:raise RuntimeError(f'Pipeline update/latent audit failed {self.steps}')
        ts=self.pipe.scheduler.timesteps.detach().cpu().contiguous().numpy()
        sig=self.pipe.scheduler.sigmas.detach().cpu().contiguous().numpy()
        return {'scheduler_updates':self.steps,'timesteps_sha256':hashlib.sha256(ts.tobytes()).hexdigest(),'sigmas_sha256':hashlib.sha256(sig.tobytes()).hexdigest(),'initial_latent_sha256':self.latent_sha,'initial_latent_shape':self.latent_shape}
def install(pipe,backbone,arm,identity=False):
    kind,num=ARMS[arm]
    if kind=='VDE':
        if identity:num=50
        return VDEController(pipe.transformer,num)
    if identity:num=1
    return FluxTaylorController(pipe.transformer,num) if backbone=='FLUX' else SD3TaylorController(pipe.transformer,num)
def run_one(pipe,inst,ctl,backbone,index):
    ctl.reset();inst.reset()
    prompt=FREEZE['prompts_in_original_order'][index]
    seed=FREEZE['backbones'][backbone]['seed_per_occurrence'][index]
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize();start.record()
    with torch.inference_mode():
        image=pipe(prompt,height=1024,width=1024,num_inference_steps=50,guidance_scale=GUIDANCE[backbone],generator=torch.Generator().manual_seed(seed)).images[0]
    end.record();torch.cuda.synchronize()
    elapsed=start.elapsed_time(end)*0.001
    trace=ctl.audit();trace.update(inst.receipt())
    return image,elapsed,trace
def gate_ref_path(backbone,index):
    base=ROOT/'PROVENANCE'/('FLUX_ORIGINAL/outputs/flux/full200_final' if backbone=='FLUX' else 'SD35_37583/outputs/sd35/full200_distributed')
    shards=sorted(base.glob('reference_nfe50/part*')) if backbone=='FLUX' else sorted(base.glob('reference_nfe50*'))
    rows=[p/('%04d'%index)/'image.png' for p in shards]
    found=[p for p in rows if p.is_file()]
    if len(found)!=1:raise RuntimeError(f'Reference index {index} count {len(found)}')
    return found[0]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--backbone',choices=['FLUX','SD35'],required=True);ap.add_argument('--arm',choices=list(ARMS),required=True);ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=200);ap.add_argument('--identity',action='store_true');a=ap.parse_args()
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','DIFFUSERS_OFFLINE'):
        if os.environ.get(k)!='1':raise RuntimeError(k+' must be 1')
    if not 0<=a.start<a.stop<=200:raise RuntimeError('Bad range')
    torch.set_grad_enabled(False)
    pipe=load_pipe(a.backbone);inst=Instrument(pipe);ctl=install(pipe,a.backbone,a.arm,a.identity)
    if a.identity:
        image,seconds,trace=run_one(pipe,inst,ctl,a.backbone,0)
        ref=Image.open(gate_ref_path(a.backbone,0));x=image_array(image);y=image_array(ref)
        out={'status':'PASS' if np.array_equal(x,y) else 'FAIL','backbone':a.backbone,'arm':a.arm,'pixel_equal':bool(np.array_equal(x,y)),'max_pixel_diff':int(np.max(np.abs(x.astype(np.int16)-y.astype(np.int16)))),'trace':trace,'latency_seconds':seconds,'reference':str(gate_ref_path(a.backbone,0))}
        gate=ROOT/'PROTOCOL_GATES'/f'{a.backbone}_{a.arm}_NO_CACHE_IDENTITY.json';gate.parent.mkdir(parents=True,exist_ok=True)
        if gate.exists():raise RuntimeError('Identity gate already exists')
        gate.write_text(json.dumps(out,indent=2)+'\n')
        print(json.dumps({'gate':str(gate),'status':out['status'],'pixel_equal':out['pixel_equal']}),flush=True)
        if out['status']!='PASS':raise RuntimeError('No-cache pipeline identity failed')
        return
    gate=ROOT/'PROTOCOL_GATES'/f'{a.backbone}_{a.arm}_NO_CACHE_IDENTITY.json'
    if not gate.is_file() or json.loads(gate.read_text()).get('status')!='PASS':raise RuntimeError('Identity gate missing')
    outbase=ROOT/a.backbone/OUT[a.arm]
    outbase.mkdir(parents=True,exist_ok=True)
    for index in range(a.start,a.stop):
        dest=outbase/f'{index:04d}';png=dest/'image.png';meta=dest/'stats.json'
        if dest.exists():
            if not png.is_file() or not meta.is_file():raise RuntimeError('Partial output collision '+str(dest))
            old=json.loads(meta.read_text());expected=FREEZE['prompts_in_original_order'][index]
            if old.get('prompt')!=expected or old.get('image_sha256')!=sha(png) or old.get('canonical_prompt_index')!=index:raise RuntimeError('Existing output validation failed '+str(dest))
            print(json.dumps({'index':index,'reused':True}),flush=True);continue
        image,seconds,trace=run_one(pipe,inst,ctl,a.backbone,index)
        if image.size!=(1024,1024):raise RuntimeError('Image size mismatch')
        dest.mkdir(exist_ok=False)
        image.save(png)
        ref=gate_ref_path(a.backbone,index)
        data={'schema_version':1,'experiment':'IMAGE_BASELINES_DRAWBENCH200','backbone':a.backbone,'arm':a.arm,'method':ARMS[a.arm][0],'parameter':ARMS[a.arm][1],'canonical_prompt_index':index,'prompt':FREEZE['prompts_in_original_order'][index],'seed':FREEZE['backbones'][a.backbone]['seed_per_occurrence'][index],'model_revision':REVISIONS[a.backbone],'height':1024,'width':1024,'dtype':'bfloat16','guidance_scale':GUIDANCE[a.backbone],'num_inference_steps':50,'scheduler_class':pipe.scheduler.__class__.__name__,'scheduler_config':dict(pipe.scheduler.config),'image_sha256':sha(png),'reference_sha256':sha(ref),'reference_path':str(ref),'runtime_seconds':seconds,'trace':trace,'implementation_identity':('TaylorSeer-adapted SD3.5' if a.backbone=='SD35' and a.arm.startswith('taylor') else 'official TaylorSeer FLUX blocks adapted interface' if a.arm.startswith('taylor') else 'VDE-core + VF image anchors, adapted budget-matched comparison')}
        meta.write_text(json.dumps(data,indent=2,default=str)+'\n')
        print(json.dumps({'index':index,'arm':a.arm,'backbone':a.backbone,'seconds':seconds,'full':trace['full_refresh_count'],'scheduler':trace['scheduler_updates']}),flush=True)
if __name__=='__main__':main()
