#!/usr/bin/env python3
"""Fail-closed 8-row DrawBench200 result aggregation and manuscript rows."""
import csv,datetime,hashlib,json,statistics
from pathlib import Path
from image_supervisor import ROOT,FOLDERS,EXPECTED,audit_arm
LABEL={'taylor_n4':'TaylorSeer N4/O1/W5','taylor_n6':'TaylorSeer N6/O1/W5','vde_nfe14':'VDE-core + VF image anchors NFE14','vde_nfe10':'VDE-core + VF image anchors NFE10'}
def main():
 rows=[]
 for b in ('FLUX','SD35'):
  timing=json.loads((ROOT/'BENCHMARK'/b/'MATCHED_10X3.json').read_text())
  if timing['status']!='PASS':raise RuntimeError('Timing not PASS')
  for arm,folder in FOLDERS.items():
   audit=audit_arm(b,arm,200)
   fidelity_path=ROOT/'EVALUATION'/b/'FIDELITY'/f'{arm}_AGGREGATE.json'
   semantic_path=ROOT/'EVALUATION'/b/'SEMANTIC'/f'{arm}_AGGREGATE.json'
   fidelity=json.loads(fidelity_path.read_text());semantic=json.loads(semantic_path.read_text())
   if any(x['status']!='PASS' or x['count']!=200 for x in (audit,fidelity,semantic)):raise RuntimeError('Nonpass '+b+' '+arm)
   mean_t=statistics.mean(json.loads((ROOT/b/folder/f'{i:04d}/stats.json').read_text())['runtime_seconds'] for i in range(200))
   if abs(mean_t-fidelity['generation_latency_mean_seconds'])>1e-7:raise RuntimeError('Latency mismatch')
   speed=timing['summary'][arm]['speedup_vs_full50'];full=timing['summary']['full50']['mean_seconds'];matched=timing['summary'][arm]['mean_seconds']
   rows.append({'Backbone':'FLUX.1-dev' if b=='FLUX' else 'SD3.5 Large','Method':LABEL[arm],'ValidPairs':200,'PSNR':fidelity['psnr_mean'],'SSIM':fidelity['ssim_mean'],'LPIPS':fidelity['lpips_mean'],'ImageReward':semantic['image_reward_mean'],'CLIPScore100Cosine':semantic['clip_score_mean'],'GenerationLatency200s':mean_t,'MatchedMethodLatency10x3s':matched,'MatchedFull50Latency10x3s':full,'MatchedTimingSamples':30,'MeasuredSpeedup':speed,'FullRefreshCount':EXPECTED[arm],'OuterTransformerCalls':50,'Implementation':'TaylorSeer-adapted SD3.5' if b=='SD35' and arm.startswith('taylor') else 'TaylorSeer official FLUX block formula and adapter' if arm.startswith('taylor') else 'VDE-core + VF image anchors, adapted budget-matched comparison','OutputPath':str(ROOT/b/folder),'FidelitySource':str(fidelity_path),'SemanticSource':str(semantic_path),'TimingSource':str(ROOT/'BENCHMARK'/b/'MATCHED_10X3.json')})
 if len(rows)!=8:raise RuntimeError('Incomplete matrix')
 out=ROOT/'SUMMARY';out.mkdir(exist_ok=True)
 final={'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'experiment':'IMAGE_BASELINES_DRAWBENCH200','freeze_sha256':hashlib.sha256((ROOT/'FREEZE.json').read_bytes()).hexdigest(),'rows':rows,'latency_policy':'GenerationLatency200s from per-image metadata; measured speedup from same-device 10 prompts x 3 rounds and per-method warmup, never 50/NFE. Scoring time excluded.'}
 (out/'SUMMARY.json').write_text(json.dumps(final,indent=2)+'\n')
 with (out/'SUMMARY.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['% DrawBench200 image baselines; 200 paired images per row.','% Speedup uses matched first10 x 3-round generation-only timing on RTX PRO 6000.','% TaylorSeer counts are full block refreshes, not logical VDE NFE.','\\begin{tabular}{llrrrrrrrr}','\\toprule','Backbone & Method & Pairs & PSNR & SSIM & LPIPS & ImageReward & CLIP & Latency (s) & Speedup \\\\','\\midrule']
 for r in rows:
  m=r['Method'].replace('TaylorSeer','TaylorSeer').replace('VDE-core + VF image anchors','VDE+VF anchors')
  lines.append(f"{r['Backbone']} & {m} & 200 & {r['PSNR']:.3f} & {r['SSIM']:.4f} & {r['LPIPS']:.4f} & {r['ImageReward']:.3f} & {r['CLIPScore100Cosine']:.2f} & {r['GenerationLatency200s']:.2f} & {r['MeasuredSpeedup']:.2f}\\times \\\\")
 lines+=['\\bottomrule','\\end{tabular}']
 (out/'IMAGE_TABLE.tex').write_text('\n'.join(lines)+'\n')
 print(json.dumps({'status':'PASS','rows':8,'path':str(out)}))
if __name__=='__main__':main()
