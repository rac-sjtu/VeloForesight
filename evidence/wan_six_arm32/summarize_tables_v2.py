#!/usr/bin/env python3
import csv,json,hashlib,time,sys
from pathlib import Path
import numpy as np
R=Path(sys.argv[1])
ARMS=['raw','uniform','horizon','order','structured','structured_state']
obs=[]
for i in range(32):
 x=json.loads((R/'observer'/f'{i:04d}.json').read_text())
 assert x['occurrence_id']==i and x['target_count']==41 and x['seed']==42
 obs.append(x)
metrics={}
for a in ARMS:
 x=json.loads((R/'metrics'/f'{a}.json').read_text())
 assert x['count']==32 and [q['occurrence_id'] for q in x['rows']]==list(range(32))
 metrics[a]=x
def values(a,k):
 if k=='Ev':return np.array([z['per_arm_relative_velocity_error'][a]['mean'] for z in obs],dtype=float)
 return np.array([z[k] for z in metrics[a]['rows']],dtype=float)
def paired(a,b,k):
 d=values(a,k)-values(b,k)
 rng=np.random.default_rng(42);idx=rng.integers(0,len(d),size=(10000,len(d)))
 draws=d[idx].mean(axis=1)
 return float(d.mean()),[float(np.quantile(draws,.025)),float(np.quantile(draws,.975))]
rows=[]
for a in ARMS:
 row={'arm':a,'Ev':float(values(a,'Ev').mean()),'PSNR':float(values(a,'psnr').mean()),
      'SSIM':float(values(a,'ssim').mean()),'LPIPS':float(values(a,'lpips').mean()),
      'latency_sec':float(values(a,'generation_latency_seconds').mean()),
      'logical_nfe':9,'physical_dit_calls':18,'valid_occurrences':32}
 rows.append(row)
with (R/'TABLE3_METRICS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(R/'TABLE3_METRICS.json').write_text(json.dumps({'schema':'wan.ablation.normalized_sigma.formula_v2.table3','rows':rows,'Ev_scope':'same-state pre-residual core proposal; structured_state uses same pre-feedback proposal as structured','closed_loop_scope':'PSNR/SSIM/LPIPS against exact same Full50 videos, seed42'},indent=2))
manifest=json.loads((R/'FROZEN_FORMULA_MANIFEST.json').read_text())
matrix=[]
for a in ARMS:
 matrix.append({'arm':a,'core_increment':manifest['arms'][a],
  'normalized_sigma_coordinate':True,'mean_interval_curvature':True,
  'elapsed_step_horizon':a in ('horizon','structured','structured_state'),
  'trend_curvature_core_caps':manifest['core_caps'][a],
  'residual_calibration':True,'StateCons':a=='structured_state',
  'CGA_gain_modulation':a=='structured_state'})
(R/'APPENDIX_TABLE11_INTERVENTION_MATRIX.json').write_text(json.dumps({'schema':'wan.ablation.normalized_sigma.formula_v2.table11','rows':matrix},indent=2))
deltas=[]
for a in ARMS:
 if a=='structured_state':continue
 for metric,key,direction in [('Ev','Ev','lower'),('PSNR','psnr','higher'),('SSIM','ssim','higher'),('LPIPS','lpips','lower'),('latency_sec','generation_latency_seconds','lower')]:
  mean,ci=paired(a,'structured_state',key)
  deltas.append({'arm':a,'reference_arm':'structured_state','metric':metric,
     'arm_minus_reference_mean':mean,'paired_bootstrap_95CI':ci,'n':32,'better_direction':direction})
(R/'APPENDIX_TABLE12_PAIRED_ENDPOINT_DIFFERENCES.json').write_text(json.dumps({'schema':'wan.ablation.normalized_sigma.formula_v2.table12','rows':deltas,'bootstrap':'10000 resamples of 32 paired occurrences; seed42'},indent=2))
receipt={'status':'COMPLETE','count_videos':192,'observer_prompt_count':32,'observer_targets':1312,
 'gpu_evaluated_pairs':192,'logical_nfe':9,'physical_dit_calls':18,
 'manifest_sha256':hashlib.sha256((R/'FROZEN_FORMULA_MANIFEST.json').read_bytes()).hexdigest(),
 'summary_files':['TABLE3_METRICS.csv','TABLE3_METRICS.json','APPENDIX_TABLE11_INTERVENTION_MATRIX.json','APPENDIX_TABLE12_PAIRED_ENDPOINT_DIFFERENCES.json'],
 'created_at':time.time()}
(R/'receipts'/'ABLATION_COMPLETE_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'status':'COMPLETE','table3_rows':rows,'receipt':receipt},indent=2))
