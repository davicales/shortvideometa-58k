# ShortVideoMeta-58K & Cross-Platform Wrapper Provenance Benchmark

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25677568.svg)](https://doi.org/10.5281/zenodo.25677568)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--1370--0658-A6CE39)](https://orcid.org/0009-0002-1370-0658)
[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](LICENSE)

Open, strictly anonymized research datasets, reproducible analysis scripts, publication-grade figures, and preprint PDFs for studying short-form video curation, overlay/watermark localization, wrapper contamination, and flip-resistant perceptual hashing.

- **Version DOI (`v1.0.0`):** `10.5281/zenodo.25677568` (https://doi.org/10.5281/zenodo.25677568)
- **Concept DOI (all versions):** `10.5281/zenodo.25677567` (https://doi.org/10.5281/zenodo.25677567)
- **Author:** Hieu Nguyen — [ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)
- **Companion CLI:** [short-video-provenance-kit](https://github.com/davicales/short-video-provenance-kit)

## Privacy, Legal Scope & Methodological Notice
- **Zero raw media:** No video files, audio tracks, thumbnails, or frames are distributed.
- **Zero PII / identifiers:** All clip, channel, video, cluster, BGM, and hook IDs are truncated salted SHA-256 pseudonyms.
- **Fail-closed leak check:** Verified `0` URLs, `0` Windows paths, `0` emails, and `0` cloud-storage references across all 8 exported tables (`results/computed_metrics.json`).
- **License scope:** **CC-BY-4.0** applies **solely** to the derived anonymized metadata tables, annotations, and original preprint manuscripts — it grants **no** rights to any original third-party media (none distributed). Scripts & Hugging Face Space demo are under **MIT**.
- **2027-01-01 Audit Summary (`results/leakage_audit_2027.json`):**
  - Naive 5-fold `StratifiedKFold` overlaps **89.04%** `source_video_uid`, **27.88%** `cluster_uid`, and **100%** `channel_uid`.
  - Under `GroupKFold(channel_uid)`, `HistGB` metadata-only drops `0.5656 → 0.3917 ± 0.1147` (`BA: 0.5971 → 0.4221`), `LogReg (+OCR)` drops `0.8569 → 0.7253 ± 0.0830`, and OCR-only `HistGB` (`0.9395`) slightly outperforms full features (`0.9360`), while a depth-3 `DecisionTree` on OCR features alone achieves `0.9368` — confirming strong label circularity.
  - Paper 1 duration gap (`+0.93 s`, `+28.62%`, Cliff's `δ = 0.1692`) holds under `source_video_uid` cluster bootstrap (`95% CI: [+0.87, +0.97] s`) but **crosses zero under `channel_uid` cluster bootstrap (`95% CI: [-1.06, +1.68] s`)**.
  - Human dual-annotator validation (`human_validation_template_200.csv`) remains intentionally **empty / pending**.

## Preprints Included (`papers/`)
1. **ShortVideoMeta-58K** (`paper1_shortvideometa_58k.pdf`) — Anonymized metadata analysis of **58,714 clips** (57.15 hrs, 30 fps), **3,153 BGM tempo tracks**, **1,560 action hooks**, **455 aesthetic purity audits**, and **46,375 automated purge records**.
   - Key result: text-free clips are **28.6% longer** (median `4.18s` vs `3.25s`, Mann–Whitney *p* = `6.44e-275`).
   - Key result: OCR overlays (`n=34,290`) cover median `1.87%` frame area (mean `3.38%`) and concentrate at median `center_y = 0.8913`, making **78.47%** of clips salvageable.
2. **Wrapper Contamination & Mirror-Flip dHash Blindness** (`paper2_wrapper_taxonomy.pdf`) — Empirical study of **1,933 moderated specimens**, **51 unframing recipes**, and **353 64-bit dHash vectors**.
   - Key result: median active content area after unframing is **57.9%** (~40% decorative wrapper framing).
   - Key result: horizontal mirror-flip yields median Hamming distance **30.0 / 64 bits** against unflipped dHash.
3. **Empirical Baselines, Hash Attack Robustness & Fail-Closed Reliability** (`paper3_benchmarks_and_reliability.pdf`, `v1.1.0`) — 5-fold stratified CV baselines (`N=58,714`, Macro-F1 `0.5656 → 0.9745`), synthetic 6-attack hash robustness benchmark (`dHash`/`pHash` vs dual-orientation `*_flip`: ROC-AUC `0.443 → 1.000` on mirror flip), and anonymized reliability logs (`669` LLM/Vision calls, `3,426` browser tasks, `518` preflight events).

## Hugging Face Assets
- **Dataset:** https://huggingface.co/datasets/cetha/shortvideometa-58k
- **Live ZeroGPU Demo:** https://huggingface.co/spaces/cetha/short-video-provenance-auditor

## Repository Structure
```text
research_publications/
├── datasets/                  # Anonymized Parquet & CSV tables (0 privacy leaks)
├── figures/                   # 6 publication-grade 300-DPI PNG + vector PDF figures
├── papers/                    # HTML sources + compiled A4 preprint PDFs
├── results/
│   └── computed_metrics.json  # Exact reproducible statistics + privacy audit report
├── scripts/
│   ├── build_research_artifacts.py
│   └── render_preprints_pdf.py
├── hf_space/                  # Gradio companion app (ZeroGPU-ready)
│   ├── app.py
│   └── requirements.txt
├── APPLICATION_DRAFTS.md      # Grant/credit application drafts (TRC, Templar, Inference.net, Exa, Anthropic, OpenAI)
├── CITATION.cff
└── LICENSE
```

## Quick Reproduction
```bash
python scripts/build_research_artifacts.py
python scripts/render_preprints_pdf.py
```

## Companion Publishing Checklist
1. Register **ORCID** (`orcid.org/register`) and fill `<Author Name>` + ORCID in `CITATION.cff`, `LICENSE`, and both `papers/*.html`, then re-run `scripts/render_preprints_pdf.py`.
2. Create a public GitHub repo (e.g. `shortvideometa-58k`), push this folder, and create release `v1.0.0`.
3. Sign in to **Zenodo** (linked to ORCID & GitHub), archive release `v1.0.0` + both PDFs to receive a free **DOI** (auto-syncs to ORCID Works).
4. Add the Zenodo DOI manually to **Google Scholar** (`My profile` → `+`).
5. Push `hf_space/` to a public **Hugging Face Space** and `datasets/` to a **Hugging Face Dataset** card.
6. Apply to independent-friendly programs using `APPLICATION_DRAFTS.md`.
