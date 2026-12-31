---
license: cc-by-4.0
task_categories:
  - tabular-classification
  - image-feature-extraction
  - video-classification
language:
  - en
tags:
  - short-form-video
  - provenance
  - watermark-detection
  - perceptual-hashing
  - content-moderation
  - multimodal-metadata
size_categories:
  - 10K<n<100K
configs:
  - config_name: clips_58k
    data_files:
      - split: train
        path: https://raw.githubusercontent.com/davicales/shortvideometa-58k/main/datasets/shortvideometa_58k_clips.parquet
  - config_name: purged_audit
    data_files:
      - split: train
        path: https://raw.githubusercontent.com/davicales/shortvideometa-58k/main/datasets/shortvideometa_purged_audit.parquet
  - config_name: bgm
    data_files:
      - split: train
        path: https://raw.githubusercontent.com/davicales/shortvideometa-58k/main/datasets/shortvideometa_bgm.csv
  - config_name: action_hooks
    data_files:
      - split: train
        path: https://raw.githubusercontent.com/davicales/shortvideometa-58k/main/datasets/shortvideometa_action_hooks.csv
  - config_name: zen_audit
    data_files:
      - split: train
        path: shortvideometa_zen_audit.csv
  - config_name: specimen_ledger
    data_files:
      - split: train
        path: https://raw.githubusercontent.com/davicales/shortvideometa-58k/main/datasets/specimen_ledger_anonymized.csv
  - config_name: unframe_recipes
    data_files:
      - split: train
        path: unframe_recipes_anonymized.csv
  - config_name: video_fingerprints
    data_files:
      - split: train
        path: video_fingerprints_anonymized.csv
  - config_name: llm_gateway_usage
    data_files:
      - split: train
        path: llm_gateway_usage_anonymized.csv
  - config_name: gateway_outcomes
    data_files:
      - split: train
        path: gateway_task_outcomes_agg.csv
  - config_name: preflight_events
    data_files:
      - split: train
        path: preflight_pipeline_events_agg_v1_2.csv
  - config_name: human_validation_template
    data_files:
      - split: validation
        path: human_validation_template_200.csv
---

# ShortVideoMeta-58K & Cross-Platform Wrapper Provenance Benchmark

Strictly anonymized, **zero-media** multimodal metadata dataset suite by **Hieu Nguyen** ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)).

- **Zenodo DOI (`v1.0.0`):** [`10.5281/zenodo.25677568`](https://doi.org/10.5281/zenodo.25677568) (Concept: [`10.5281/zenodo.25677567`](https://doi.org/10.5281/zenodo.25677567))
- **GitHub (Code, Scripts, 3 Preprint PDFs):** https://github.com/davicales/shortvideometa-58k
- **Companion Python CLI (`svpk v0.2.0`, MIT, JOSS draft):** https://github.com/davicales/short-video-provenance-kit
- **Live ZeroGPU Demo:** https://huggingface.co/spaces/cetha/short-video-provenance-auditor

## Included Preprints
1. *ShortVideoMeta-58K* — 58,714 clips (57.15 hrs, 30 fps), 46,375 purge records, 3,153 BGM tracks, 1,560 action hooks, 455 aesthetic purity audits.
2. *Wrapper Contamination & Mirror-Flip dHash Blindness* — 1,933 moderated specimens, 51 unframe recipes (~40% non-content framing), 353 multi-offset 64-bit `dHash` fingerprints.
3. *Empirical Baselines, Hash Attack Robustness & Fail-Closed Reliability* (`v1.1.0`) — 5-fold stratified CV baselines (`N=58,714`, Macro-F1 `0.5656 → 0.9745`), 6-attack hash benchmark (`dHash`/`pHash` vs dual-orientation `*_flip`: ROC-AUC `0.443 → 1.000`), and operational logs (`669` LLM/Vision calls, `3,426` browser tasks, `518` preflight events).

## Quick Load
```python
from datasets import load_dataset
ds = load_dataset("cetha/shortvideometa-58k", "zen_audit", split="train")
print(len(ds), ds[0])
```

## Privacy, Legal Scope & Datasheet Notes
- **License Scope Clarification:** **CC-BY-4.0** applies **solely** to the derived, strictly anonymized metadata tables, computed features, annotations, and original manuscripts in this dataset suite. It grants **no** license or rights to any original third-party video files, audio tracks, frames, thumbnails, or platform content (none of which are distributed). **MIT** applies to accompanying scripts and demo code.
- **Zero-Media Guarantee:** Zero video pixels, zero audio tracks, zero raw OCR strings, zero URLs/paths/emails. All IDs are truncated salted SHA-256 pseudonyms verified fail-closed (`0` leaks across all exported tables).
- **Known Methodological Limitations (2027-01-01 Audit):**
  - *Hierarchical Grouping & Leakage Audit (`results/leakage_audit_2027.json`):* Naive 5-fold stratified CV overlaps **89.04%** `source_video_uid`, **27.88%** `cluster_uid`, and **100%** `channel_uid`. Under `GroupKFold(channel_uid)`, `HistGB` metadata-only falls `0.5656 → 0.3917 ± 0.1147` (`BA: 0.5971 → 0.4221`) and `LogReg (+OCR)` falls `0.8569 → 0.7253 ± 0.0830`.
  - *Label Circularity Proven:* A depth-3 `DecisionTree` using only 4 OCR geometry features hits **`0.9368`** Macro-F1 (`GroupKFold source_video_uid`), and `HistGB_ocr_only` (`0.9395`) slightly beats `HistGB_meta_plus_ocr` (`0.9360`) under `channel_uid` hold-out. Do **not** cite `0.9745` as independent semantic generalization.
  - *Channel-Confounded Significance:* The `+0.93 s` (`+28.62%`, Cliff's `δ = 0.1692`) duration gap holds under `source_video_uid` cluster bootstrap (`95% CI: [+0.87, +0.97] s`) but **crosses zero under `channel_uid` cluster bootstrap (`95% CI: [-1.06, +1.68] s`)**.
  - *Human Gold Set Status:* `human_validation_template_200.csv` is intentionally **empty** (unlabelled). Inter-annotator agreement (Cohen's κ / Krippendorff's α) with two independent human annotators is pending.
  - *Operational Logs Notice:* `preflight_events` now loads `preflight_pipeline_events_agg_v1_2.csv` (strictly generic pipeline stages; preserves `PREFLIGHT` = `456 + 62 = 518`). Future releases will include a manual TP/FP/FN/TN audit of intercepted preflight events.

## Citation
```bibtex
@dataset{nguyen_2026_shortvideometa58k,
  author    = {Nguyen, Hieu},
  title     = {ShortVideoMeta-58K \& Cross-Platform Wrapper Provenance Benchmark},
  year      = {2026},
  version   = {1.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25677568},
  url       = {https://doi.org/10.5281/zenodo.25677568}
}
```
