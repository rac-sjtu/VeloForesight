# Recovered FLUX and SD3.5 image sprint code

These are byte-preserving copies of the VeloForesight **Ours** image core and
controlled runners found on host 27838 under
`/root/autodl-tmp/VeloForesight_image/{flux_sprint_20260830,
sd35_sprint_20260830}`. The two core files have identical SHA256:
`7dbdb3f12559f242debdc0a76aacf430c827efea83d1ae40245e8654bd8401b1`.
The runners contain actual 10/14 exact-anchor lists, require local checkpoints
and offline flags, and reset the core for each prompt. They are genuine image
method implementations. On this host, the accompanying records cover an
interface/synthetic audit and sprint setup; no DrawBench200 final run receipt
was located. Their correspondence to the paper's final 200-image outputs is
therefore **unverified**.

The runner CLI requires `--spectrum-source` even in `--mode ours`; it checks
the presence of the original Spectrum adapter. The recovered video snapshot
contains compatible `src/pipelines/{flux_forward,sd3_forward}.py` paths, but
using that path as a substitute for the original image Spectrum snapshot has
not been GPU validated. Supply the actual local image Spectrum source where
available. Each prompt shard line is `<canonical_index>\t<prompt>`.

Example one-prompt invocation after creating a one-line shard and verifying an
idle GPU and complete local checkpoint:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DIFFUSERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
python method/image_sprint_20260830/flux/run_flux_controlled.py \
  --mode ours --nfe 14 --model-path /local/FLUX.1-dev \
  --model-revision 3de623fc3c33e44ffbe2bad470d0f45bccf2eb21 \
  --spectrum-source /local/image-spectrum --prompt-shard /local/one_prompt.tsv \
  --output-dir /local/new_flux_output
python method/image_sprint_20260830/sd35/run_sd35_controlled.py \
  --mode ours --nfe 10 --model-path /local/SD3.5-Large \
  --spectrum-source /local/image-spectrum --prompt-shard /local/one_prompt.tsv \
  --output-dir /local/new_sd35_output
```

The local machine has no installed image runtime or GPU smoke record for these
copies. Syntax and frozen-anchor checks are CPU validated; checkpoint loading
and pixel/trace equivalence remain unverified.
