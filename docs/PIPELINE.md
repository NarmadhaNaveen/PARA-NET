# Pipeline stages

The scripts in `pipeline/` are the cells of the notebook, in order. They run in one shared namespace
(`scripts/run_pipeline.py`, or the notebook kernel). Each stage saves its work on the data drive and records
completion in a `state.json`, so a rerun skips finished work and resumes interrupted work.

| # | Script | What it does | Main outputs |
|---|---|---|---|
| 00 | `00_install.py` | Installs nnU-Net v2 and TotalSegmentator; stops if a core package changed version (restart, then rerun) | — |
| 01 | `01_environment.py` | Installs remaining packages; mounts Google Drive on Colab | — |
| 02 | `02_config.py` | Preprocessing configuration `C`, folders, plotting style, state helpers | `meta/config.json` |
| 03 | `03_helpers.py` | Download, resampling (1.5×0.8×0.8 mm), ROI crop (20 mm margin), ΔHU statistics, plotting helpers | — |
| 04 | `04_msd_task07.py` | MSD Task07 → ROI crops | `proc/msd/*.npz`, `meta/msd_cases.csv` |
| 05 | `05_panorama_labels.py` | PANORAMA label index and case selection | `meta/panorama_cases.csv` |
| 06 | `06_panorama_images.py` | PANORAMA images from Zenodo → ROI crops (resumable per case) | `proc/panorama/*.npz` |
| 07 | `07_panorama_samples.py` | Sample-case figure | `figs/03b_panorama_samples.png` |
| 08 | `08_metadata_split.py` | Attenuation bins, low-contrast flag, patient-level stratified split | `meta/split.csv` |
| 09 | `09_tumour_gallery.py` | Tumour gallery across attenuation bins | `figs/08_gallery.png` |
| 10 | `10_exploratory_visuals.py` | Cohort composition, ΔHU spectrum, contrast vs size, gallery | `figs/05_overview`, `06_dhu_spectrum`, `07_contrast_vs_size`, `08_gallery` |
| 11 | `11_local_cache.py` | Copies crops to a fast local cache (memory-mapped) | `<local_root>/cache` |
| 12 | `12_hu_decoupling.py` | HU-decoupling operator (attenuation / texture streams) used by the U-Net-family engine | `figs/10_decoupling_demo` |
| 13 | `13_figure_style.py` | Contour colours and `overlay()` for all later figures | — |
| 14–22 | `14_…` – `22_…` | Shared U-Net-family engine: patch sampling, datasets, model, losses, training loop, sliding-window inference, case metrics | — |
| 23 | `23_setup.py` | Main configuration `CFG`, model registry, paths, RA transform `ra_map()` | `results/…/state.json` |
| 24 | `24_stageA_anatomy_labels.py` | Stage A · PANORAMA anatomy labels aligned to the ROI crops | `proc/panorama_anatomy/` |
| 25 | `25_stageB_unet_family.py` | Stage B · U-Net, Attention U-Net, SegResNet, UNet++ (3 seeds each) | `ckpt/<run_id>/*/best.pt`, Figure 2 |
| 26 | `26_stageC_nnunet.py` | Stage C · Dataset 501; nnU-Net reference run (100 epochs) and nnU-Net v2 comparator (225 epochs) | `nnunet/results/Dataset501_PDACROI/` |
| 27 | `27_stageD1_anatomy_dataset.py` | Stage D1 · Dataset 502 (7 classes) | `nnunet/preprocessed_502.tar` |
| 28 | `28_stageD2_paranet.py` | Stage D2 · ResEnc-M plans, Dataset 503 (CT + RA), MedNeXt trainer, memory probe, training of PARA-Net and its ablation | `nnunet/results/Dataset50[23]_*/`, Figures 1, 2c, 3b |
| 29 | `29_stageD3_extra_seeds.py` | Stage D3 · seeds 2–3 of PARA-Net, the ablation and nnU-Net v2 | `…_s2`, `…_s3` run folders |
| 30 | `30_evaluation_engine.py` | One evaluation engine for all models, cohorts and ROI sources (cached, resumable) | — |
| 31 | `31_stageE_dev_validation.py` | Stage E · development validation | `eval/<model>/val_gt.csv` |
| 32 | `32_stageF_confirmation_auto_roi.py` | Stage F · confirmation cohort, TotalSegmentator automatic ROI with fallback | `proc/panorama_confirm/`, `proc/auto_roi/`, Figure 3 |
| 33 | `33_stageF2_msd_cptac.py` | Stage F2 · MSD–PANORAMA duplicate removal; CPTAC-PDA + CPTAC-CCRCC independent cohort | `final/msd_overlap.json`, `final/indep_cohort.json` |
| 34 | `34_stageG_protocol.py` | Stage G · analysis protocol with checkpoint hashes and cohort digests | `final/protocol_main.json` |
| 35 | `35_stageH_evaluation.py` | Stage H · every model × cohort × ROI source | `eval/<model>/<cohort>_<roi>.csv` |
| 36 | `36_stageI_statistics.py` | Stage I · permutation tests, bootstrap CIs, Holm, AUROC, DeLong | `final/tables/*.csv` |
| 37 | `37_stageI2_tables.py` | Stage I2 · cohort characteristics, subgroups, compute cost | `final/tables/*.csv` |
| 38 | `38_stageJ_figures.py` | Stage J · Figures 4–15 (300 dpi PNG + PDF) | `final/figures/` |
| 39 | `39_stageK_report.py` | Stage K · report | `final/report_main.md` |
| 40 | `40_figure_collection.py` | Copies every figure into one folder | `final/all_figures/` |

`tools/restyle_qualitative.py` restyles a saved qualitative figure (contrast window, bold outlines, no title). It is not part of the pipeline.

## Folder layout on the data drive

```
<drive_root>/<project>/
├── raw/                    downloads kept on the drive only when keep_raw_on_drive is true
├── proc/                   ROI crops (.npz): panorama, msd, panorama_anatomy, panorama_confirm, auto_roi/<cohort>
├── meta/                   case tables, split, config.json
├── ckpt/<run_id>/          U-Net-family checkpoints (best.pt, history.csv, done.json)
├── nnunet/                 nnU-Net results, plans, preprocessed archives, RA statistics
├── results/fast/<run_id>/  eval/ (cached per-case metrics), final/ (protocol, tables, figures, report), state.json
└── totalseg_weights/
```
