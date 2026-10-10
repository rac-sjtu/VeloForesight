# Optional adapted baselines and archived tables

The main VeloForesight inference entries under `method/run_image.py` and `method/run_video.py` do not import the optional adapted VDE, Spectrum, or TaylorSeer runners. Their saved experimental material remains available separately for comparison and provenance:

- [`baselines/image_drawbench200/`](../baselines/image_drawbench200/README.md) contains the local DrawBench200 TaylorSeer and VDE adaptations, frozen configuration, and source audit. These are adapted comparisons, not official end-to-end implementations of those methods.
- `method/frozen_video_20260902/` retains historical video experiment code, including baseline-related adapters needed for the original archive. It is not the Quick Start entry.
- [`THIRD_PARTY.md`](../THIRD_PARTY.md) documents upstream source and license boundaries. In particular, the presence of a paper citation does not grant a software redistribution license.

Saved-result table rebuilders are available without model inference:

```bash
python tools/rebuild_image_drawbench200.py --out output/archived-image-table
python tools/rebuild_wan_six_arm32.py --out output/archived-wan-ablation-table
```

These commands rebuild tables from **existing archived records**. They do not score newly generated VeloForesight samples and should not be presented as a new experimental run. Choose new output directories; the scripts reject existing outputs.
