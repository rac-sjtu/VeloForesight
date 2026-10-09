# Third-party source and licenses

The archived candidate paper source contains the ICLR 2027 conference style and bibliography style files plus `natbib.sty`. These files are retained byte-for-byte with the candidate source package so that its LaTeX dependencies remain inspectable. Their upstream notices remain in the files; this repository does not relicense them.

VeloForesight experiments compare or integrate with external projects including Diffusers, Spectrum, VDE, TaylorSeer, FLUX.1-dev, SD3.5 Large, Wan2.1, and HunyuanVideo. Their model weights and full upstream repositories are not uploaded here. Before any adapted upstream source is added to this archive, preserve the exact upstream commit or release, its license/notice, and the local patch identity. A paper citation alone is not a code license.

The DrawBench200 baseline implementation copied byte-for-byte from the 24928 run is under `baselines/image_drawbench200/`. It adapts TaylorSeer and VDE to Diffusers image pipelines. The frozen source audit records TaylorSeer tree commit `704ee98c74f7f04da443daa3c0aa2cc7803d86e3`; its upstream GPL-3.0 license is retained at `licenses/TaylorSeer-GPL-3.0.txt`. The VDE source audit is at `evidence/image_baselines/runtime_receipts/SOURCE/SOURCE_SHA_AUDIT.json`; the 24928 source snapshot did not include a VDE license file, so this archive makes no license claim for upstream VDE. The local adapted runner is kept as provenance, not represented as official upstream code.

The copied `evidence/` scripts come from local experiment archives. Their execution-source identity is tracked separately in `provenance/` and must not be inferred from a similarly named upstream project.

The 27838 recovery under `method/frozen_video_20260902/` preserves a local
experiment tree that also contains historical Spectrum/baseline adapters.
Those adapter files are retained for byte-level import provenance; they are
not represented as VeloForesight inventions. Their precise upstream commit and
license mapping has not yet been recovered, so this private archive does not
assert a separate redistribution license for them. The image sprint runners
under `method/image_sprint_20260830/` import local Diffusers/Spectrum APIs;
their dependency source is not bundled here.
