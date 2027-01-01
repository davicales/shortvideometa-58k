# ShortVideoMeta-58K & Wrapper Provenance Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25677568.svg)](https://doi.org/10.5281/zenodo.25677568)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--1370--0658-A6CE39)](https://orcid.org/0009-0002-1370-0658)
[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](LICENSE)

Anonymized, zero-media research tables, analysis scripts, 9 figures, and 3 PDF reports covering short-form video overlays, wrapper framing, perceptual hashing, and pipeline failure logs.

- **Version DOI (`v1.0.0`, frozen snapshot):** `10.5281/zenodo.25677568` (https://doi.org/10.5281/zenodo.25677568)
- **Concept DOI (all versions):** `10.5281/zenodo.25677567` (https://doi.org/10.5281/zenodo.25677567)
- **Author:** Hieu Nguyen ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658))
- **Companion code:** [`short-video-provenance-kit`](https://github.com/davicales/short-video-provenance-kit) (`svpk`, MIT) and [`bounded-eval`](https://github.com/davicales/bounded-eval) (MIT)
- **Hugging Face:** [Dataset](https://huggingface.co/datasets/cetha/shortvideometa-58k) | [Demo Space](https://huggingface.co/spaces/cetha/short-video-provenance-auditor)

## 2027-01-01 Audit Corrections (`results/leakage_audit_2027.json`)
After reviewing the initial `v1.0.0` / `v1.1.0` reports, two early headline numbers were retracted or narrowed:

1. **Group leakage in naive splits:** In random 5-fold `StratifiedKFold`, test clips overlapped **89.04%** of `source_video_uid`, **27.88%** of `cluster_uid`, and **100%** of `channel_uid` with train. Under `GroupKFold(channel_uid)`, metadata-only `HistGB` drops `0.5656 -> 0.3917 ± 0.1147` (`BA: 0.5971 -> 0.4221`) and `LogReg (+OCR)` drops `0.8569 -> 0.7253 ± 0.0830`.
2. **Label circularity:** A depth-3 `DecisionTree` on the 4 OCR geometry columns alone hits **`0.9368`** Macro-F1 (`GroupKFold source_video_uid`). Under channel hold-out, OCR-only `HistGB` (`0.9395`) slightly beats full features (`0.9360`). The earlier `0.9745` score recovers rule-based triage thresholds rather than independent semantic generalization.
3. **Channel-confounded duration gap:** Paper 1 reported `+0.93 s` (`+28.62%`, Cliff's `δ = 0.1692`) between text-free and text-overlay clips. Source-video cluster bootstrap (`1,000` draws) keeps the CI positive (`[+0.87, +0.97] s`), **but channel-level cluster bootstrap crosses zero (`[-1.06, +1.68] s`)**.
4. **Human validation pending:** `datasets/human_validation_template_200.csv` is intentionally empty. No LLM-generated labels are substituted for human ground truth.
5. **Automated CI verification (`.github/workflows/ci.yml`):** Every push runs `scripts/verify_dataset_integrity.py`, checking `n_clips=58,714`, `n_source_videos=16,841`, `PREFLIGHT=518` (0 sensitive stages), `0` privacy hits, `200` empty validation rows, and `dhash_50` near-duplicate counts (`353` rows, threshold `<=10/64` bits: `4` direct pairs, `0` mirror-flip-only pairs).

## Privacy & License Scope
- **Zero raw media:** No video files, audio tracks, thumbnails, or frames are included.
- **Pseudonymized IDs:** All clip, channel, video, cluster, BGM, and hook IDs are truncated salted SHA-256 hashes. Automated scan verified `0` URLs, `0` local Windows paths, `0` emails, and `0` cloud-storage references across exported tables (`results/computed_metrics.json`).
- **License scope:** **CC-BY-4.0** applies **only** to the derived anonymized metadata tables, annotations, and original PDF reports. It grants no rights to any third-party video, audio, or platform assets (none are stored or redistributed). Code and scripts are licensed under **MIT**.
- **Sanitized preflight logs (`v1.2`):** `datasets/preflight_pipeline_events_agg_v1_2.csv` removes internal stage labels while preserving `PREFLIGHT = 456 + 62 = 518` total events.

## Reports (`papers/`)
1. **ShortVideoMeta-58K** (`paper1_shortvideometa_58k.pdf`): Metadata analysis of **58,714 clips** (57.15 hrs, 30 fps) from **16,841** source videos across **18** channels (`47,626` clusters), **3,153 BGM tempo tracks**, **1,560 action hooks**, **455 aesthetic purity audits**, and **46,375 purge records**. *(See channel-level bootstrap caveat above for the duration gap.)*
2. **Wrapper Contamination & Mirror-Flip dHash Blindness** (`paper2_wrapper_taxonomy.pdf`): Audit of **1,933 moderated specimens**, **51 unframing recipes** (median active content area **57.9%**), and **353 64-bit `dHash` vectors** (mirror flip median Hamming distance **30.0 / 64 bits**).
3. **Empirical Baselines, Hash Attack Benchmark & Reliability Logs** (`paper3_benchmarks_and_reliability.pdf`, `v1.1.0`): Baseline CV suite *(superseded for `rescue_action` by `results/leakage_audit_2027.json`)*, 6-attack synthetic hash benchmark (dual-orientation `*_flip` restores mirror-flip ROC-AUC to `1.000`), and anonymized logs (`669` LLM/Vision calls, `3,426` task outcomes, `518` preflight checks).

## Repository Layout
```text
shortvideometa-58k/
├── datasets/                  # Anonymized Parquet & CSV tables (incl. v1.2 preflight CSV)
├── figures/                   # 9 PNG (300 DPI) + vector PDF figures
├── papers/                    # HTML sources + A4 PDF reports
├── results/
│   ├── computed_metrics.json
│   ├── baselines_and_reliability.json
│   └── leakage_audit_2027.json
├── scripts/                   # Reproduction & PDF build scripts
├── hf_space/                  # Gradio ZeroGPU demo source
├── OUTREACH_TEMPLATES.md
├── CITATION.cff
└── LICENSE
```

## Quick Reproduction
```bash
python scripts/build_research_artifacts.py
python scripts/run_baselines_and_paper3.py
python scripts/render_preprints_pdf.py
```
