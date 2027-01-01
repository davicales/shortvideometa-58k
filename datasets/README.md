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
        path: https://raw.githubusercontent.com/davicales/shortvideometa-58k/main/datasets/llm_gateway_usage_anonymized.csv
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

# ShortVideoMeta-58K & Wrapper Provenance Benchmark

Anonymized, **zero-media** multimodal metadata tables released by **Hieu Nguyen** ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)).

- **Zenodo DOI (`v1.0.0`, frozen):** [`10.5281/zenodo.25677568`](https://doi.org/10.5281/zenodo.25677568) (Concept: [`10.5281/zenodo.25677567`](https://doi.org/10.5281/zenodo.25677567))
- **GitHub (scripts, audit JSON, 3 PDF reports):** https://github.com/davicales/shortvideometa-58k
- **CLI toolkit (`svpk v0.2.0`, MIT):** https://github.com/davicales/short-video-provenance-kit
- **Bounded-loop eval library (`bounded-eval v0.1.0`, MIT):** https://github.com/davicales/bounded-eval
- **Live ZeroGPU Demo:** https://huggingface.co/spaces/cetha/short-video-provenance-auditor

## Included Reports
1. *ShortVideoMeta-58K*: 58,714 clips (57.15 hrs, 30 fps) from 16,841 source videos (18 channels, 47,626 clusters), 46,375 purge records, 3,153 BGM tracks, 1,560 action hooks, 455 aesthetic purity audits.
2. *Wrapper Contamination & Mirror-Flip dHash Blindness*: 1,933 moderated specimens, 51 unframe recipes (~40% non-content framing), 353 multi-offset 64-bit `dHash` fingerprints.
3. *Empirical Baselines & Reliability Logs* (`v1.1.0`, audited `2027-01-01`): 6-attack synthetic hash benchmark (dual-orientation `*_flip` reaches mirror-flip ROC-AUC `1.000`) and operational counts (`669` calls, `3,426` tasks, `518` preflight checks). Naive clip-level CV numbers for `rescue_action` are superseded by the leakage audit below.

## Quick Load
```python
from datasets import load_dataset
ds = load_dataset("cetha/shortvideometa-58k", "zen_audit", split="train")
print(len(ds), ds[0])
```

## Privacy, License Scope & Known Limitations
- **License scope:** **CC-BY-4.0** applies **solely** to the derived anonymized metadata tables, annotations, and original PDF reports. It grants no rights to any third-party video, audio, frame, thumbnail, or platform assets (none are distributed). Companion code is **MIT**.
- **Zero-media guarantee:** No pixels, audio tracks, raw OCR text, URLs, local paths, or emails. All IDs are truncated salted SHA-256 hashes (`0` leaks detected across exported tables).
- **Group leakage (`results/leakage_audit_2027.json`):** Random 5-fold CV overlaps **89.04%** `source_video_uid`, **27.88%** `cluster_uid`, and **100%** `channel_uid`. Under `GroupKFold(channel_uid)`, metadata-only `HistGB` drops `0.5656 -> 0.3917 ± 0.1147` (`BA: 0.5971 -> 0.4221`) and `LogReg (+OCR)` drops `0.8569 -> 0.7253 ± 0.0830`.
- **Label circularity:** A depth-3 `DecisionTree` on the 4 OCR geometry columns hits **`0.9368`** Macro-F1 (`GroupKFold source_video_uid`). Under channel hold-out, OCR-only `HistGB` (`0.9395`) slightly beats full features (`0.9360`). Do not cite `0.9745` as independent semantic generalization.
- **Channel confounding:** The `+0.93 s` (`+28.62%`, Cliff's `δ = 0.1692`) duration gap holds under `source_video_uid` cluster bootstrap (`95% CI: [+0.87, +0.97] s`), but crosses zero under `channel_uid` cluster bootstrap (`95% CI: [-1.06, +1.68] s`).
- **Human Gold Set pending:** `human_validation_template_200.csv` is intentionally empty. Dual-annotator Cohen's κ / Krippendorff's α validation has not been run yet.
- **Preflight CSV (`v1.2`):** `preflight_events` points to `preflight_pipeline_events_agg_v1_2.csv` (generic stage names only; `PREFLIGHT = 456 + 62 = 518` preserved).

## Citation
```bibtex
@dataset{nguyen_2026_shortvideometa58k,
  author    = {Nguyen, Hieu},
  title     = {ShortVideoMeta-58K \& Cross-Platform Wrapper Provenance Benchmark},
  year      = {2026},
  version   = {1.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25677568},
  url       = {https://doi.org/10.5281/zenodo.25677568}
}
```
