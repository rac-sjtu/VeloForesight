import os,json,hashlib,time
from pathlib import Path
import numpy as np,torch
from diffusers import DiffusionPipeline
from PIL import Image
root=Path('/root/autodl-tmp/IMAGE_BASELINES_DRAWBENCH200');manifest=json.loads((root/'FREEZE.json').read_text())
model=root/'MODELS/SD35';ref=root/'PROVENANCE/SD35_37583/outputs/sd35/full200_distributed/reference_nfe50_part0/0000/image.png'
pipe=DiffusionPipeline.from_pretrained(str(model),torch_dtype=torch.bfloat16,local_files_only=True,use_safetensors=True,variant='fp16').to('cuda:0')
assert pipe.__class__.__name__=='StableDiffusion3Pipeline'
assert pipe.scheduler.__class__.__name__=='FlowMatchEulerDiscreteScheduler'
torch.cuda.synchronize();t=time.time()
with torch.inference_mode():
 image=pipe(manifest['prompts_in_original_order'][0],height=1024,width=1024,num_inference_steps=50,guidance_scale=7.0,generator=torch.Generator().manual_seed(42)).images[0]
torch.cuda.synchronize();a=np.asarray(image).astype(np.float32);b=np.asarray(Image.open(ref).convert('RGB')).astype(np.float32)
output={'status':'PASS' if a.shape==b.shape else 'FAIL','runtime_seconds':time.time()-t,'shape':a.shape,'reference_sha256':hashlib.sha256(ref.read_bytes()).hexdigest(),'pixel_equal':bool(np.array_equal(a,b)),'mean_absolute_pixel_difference':float(np.mean(np.abs(a-b))),'max_absolute_pixel_difference':float(np.max(np.abs(a-b))),'mse':float(np.mean((a-b)**2)),'model':str(model),'reference':str(ref)}
p=root/'PROTOCOL_GATES/SD35_BASE_REFERENCE.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(output,indent=2))
print(json.dumps(output))
