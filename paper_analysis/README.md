# Paper analyses

Scripts that reproduce every table and figure of the paper *A tool to discover
morphological patterns in detrital zircons using self-supervised computer vision* and
of its Supplementary Material, from the outputs of the tool in the repository root.

The scripts are read-only with respect to the tool: they import its modules
(`paths`, `cluster_zircons`) without modifying them, read its inputs and outputs
through its `paths.py`, and write only to their own output folder.

## Requirements

1. The tool installed (`bash install.sh` in the repository root), including the
   DINOv3 ViT-S/16 weights, which Meta distributes under the DINOv3 License after an
   access request.
2. The dataset (SEM images, optical mosaics with `.Align` files, `.scancsv` spot lists),
   archived at [doi:10.5281/zenodo.24843293](https://doi.org/10.5281/zenodo.24843293),
   unzipped in the repository root so that its files are in the folders named in
   `paths.py` (see the main README).
3. The tool's pipeline run once, so that the aligned SEM images, the crops and the
   DINOv3 embedding cache exist:
   ```bash
   bash run_all.sh 1        # from the repository root
   ```
   The analyses check that the cached embeddings match the tool's grain list.
4. Additional Python packages in the tool's environment: `transformers` (DINOv2 and
   CLIP weights are downloaded from Hugging Face on first use; ResNet-50 weights from
   torchvision) and `psutil` (benchmark only).

## Running

From this folder, with the tool's Python environment (`paths.PYTHON_ENV`):

```bash
bash run_analyses.sh            # everything, in the order below
```

or step by step:

| Step | Script | Writes (under `output/`) |
|------|--------|--------------------------|
| 1 | `cluster_statistics.py` | `cache/stats_results.json`: all grains retained by the tool (reference zircons, filters, null models, stability) |
| 2 | `cluster_statistics.py --primary` | `cache/primary_results.json`: the same for the analysis set |
| 3 | `embed_variants.py` (GPU) | `cache/emb_*.npz`: the tool's 2.5 um/px crops downsampled to 6.06 um/px, the quick-look mosaic-grid crops, DINOv2, CLIP, ResNet-50 |
| 4 | `compare_variants.py` | `cache/variants_results.json` |
| 5 | `texture_controls.py` | `cache/texture_controls.json`, `cache/texture_measures.npz` |
| 5a | `size_free_comparison.py --embed-only`, then `size_free_comparison.py` (GPU) | `cache/sizefree/emb_*_{orig,norm}.npz` (adds DeiT-S/16), `cache/size_free.json` |
| 5b | `size_free_followup.py --embed-only`, then `size_free_followup.py` (GPU; post hoc) | `cache/sizefree/emb_*_nat.npz`, `nat_qc.json`, `cache/size_free_followup.json` |
| 6 | `registration_error.py` | `cache/registration_results.json`, `cache/registration_points.json` (per check point; also the +-120 um search) |
| 6a | `spot_offset_check.py` | `cache/spot_offset.json`: fraction of unknown-grain spots on a grain at the recorded and the corrected positions, best whole-mount offset with bootstrap interval, random-spot null |
| 6b | `registration_inspection.py` | `figures/regcheck/*.png` (paired BSE / optical crops of 24 random analysed and up to 12 removed spots per mount) and `cache/registration_inspection_template.csv`; `--summarize` tallies the verdicts (`cache/registration_inspection.csv` if present, else the recorded `registration_inspection_verdicts.csv`) into `cache/registration_inspection.json` |
| 7 | `make_fig_overview.py`, `make_fig_align.py`, `make_fig_clusters.py`, `make_fig_morphometrics.py` | `figures/` (Figs. 1-5), `cache/primary_texture.json` |
| 8 | `make_tables.py` | `tables/*.tex` (all tables) |
| 9 | `perf_benchmark.py` (optional) | `perf_results.json`, `figures/fig_perf_*.pdf`; runs the full pipeline in a throwaway workspace (`output/perf_bench/`, deletable) |

Steps 1-5 take from minutes to hours each. Every step reuses the files written by
the previous ones; the first script also caches the grain list (`cache/grains.npz`).

## Where each result comes from

| Paper item | Script(s) |
|------------|-----------|
| Table 1 (mounts and imaging) | `make_tables.py` |
| Table 2 (clustering, null models, stability) | `cluster_statistics.py --primary` |
| Table 3 (morphometrics of the clusters) | `compare_variants.py` |
| Tables 4, S4 (sensitivity) | `embed_variants.py`, `compare_variants.py` |
| Tables 5, S5 (representations) | `embed_variants.py`, `compare_variants.py` |
| Tables 6, S6 (size-free comparison) | `size_free_comparison.py`; last block of S6: `size_free_followup.py` |
| Table S1 (per-mount data) | `cluster_statistics.py` (both modes) |
| Table S2 (geological context) | template written by `make_tables.py` |
| Table S3 (cluster-structure statistics) | `cluster_statistics.py` (both modes) |
| Table S7 (texture controls) | `texture_controls.py`, `make_fig_morphometrics.py` |
| Table S8 (texture by minimum patch and size class) | `texture_controls.py` |
| Table S9, Section 4.1 (registration error) | `registration_error.py` |
| Table S10 (spot offset) | `spot_offset_check.py` |
| Table S11, Fig. S3 (visual registration check) | `registration_inspection.py` (verdicts in `registration_inspection_verdicts.csv`) |
| Table S12, Figs. S4-S5 (performance) | `perf_benchmark.py` |
| Fig. 1 (overview) | `make_fig_overview.py` |
| Fig. 2 (registration check) | `make_fig_align.py` |
| Fig. 3 (clusters) | `make_fig_clusters.py` (helpers in `figure_helpers.py`) |
| Figs. 4-5 (morphometrics, texture) | `make_fig_morphometrics.py` |

`common.py` holds the shared code (grain list, metadata, descriptors, clustering
statistics); `texture_features.py` defines the six interior-texture features.

## Output folder

Outputs go to `output/` (`cache/`, `figures/`, `tables/`). To write them elsewhere,
for example straight into a LaTeX manuscript folder, set:

```bash
export PAPER_ANALYSIS_OUT=/path/to/folder
```
