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
        path: shortvideometa_58k_clips.parquet
  - config_name: purged_audit
    data_files:
      - split: train
        path: shortvideometa_purged_audit.parquet
  - config_name: bgm
    data_files:
      - split: train
        path: shortvideometa_bgm.csv
  - config_name: action_hooks
    data_files:
      - split: train
        path: shortvideometa_action_hooks.csv
  - config_name: zen_audit
    data_files:
      - split: train
        path: shortvideometa_zen_audit.csv
  - config_name: specimen_ledger
    data_files:
      - split: train
        path: specimen_ledger_anonymized.csv
  - config_name: unframe_recipes
    data_files:
      - split: train
        path: unframe_recipes_anonymized.csv
  - config_name: video_fingerprints
    data_files:
      - split: train
        path: video_fingerprints_anonymized.csv
  - config_name: human_validation_template
    data_files:
      - split: validation
        path: human_validation_template_200.csv
---

# ShortVideoMeta-58K & Cross-Platform Wrapper Provenance Benchmark

Strictly anonymized, **zero-media** multimodal metadata dataset suite by **Hieu Nguyen** ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)).

- **Zenodo DOI (`v1.0.0`):** [`10.5281/zenodo.25677568`](https://doi.org/10.5281/zenodo.25677568) (Concept: `10.5281/zenodo.25677567`)
- **GitHub (Code, Scripts, Preprints):** https://github.com/davicales/shortvideometa-58k
- **Companion Python CLI (`svpk v0.2.0`):** https://github.com/davicales/short-video-provenance-kit
- **Live ZeroGPU Demo:** https://huggingface.co/spaces/cetha/short-video-provenance-auditor

## Included Tables
| Config | Rows | Description |
|---|---:|---|
| `clips_58k` | 58,714 | Short-form clip metadata (duration, aspect, OCR bbox stats, pHash cluster, salvage action) |
| `purged_audit` | 46,375 | Normalized automated purge records |
| `bgm` | 3,153 | BGM duration, estimated BPM, beat counts, reuse counts |
| `action_hooks` | 1,560 | High-energy action climax categories & cliffhanger timestamps |
| `zen_audit` | 455 | Fine-grained aesthetic purity audit (nature vs clutter vs 3D CGI) |
| `specimen_ledger` | 1,933 | Multi-platform moderation statuses & normalized rejection reasons |
| `unframe_recipes` | 51 | Channel wrapper layout taxonomy & retained active content area |
| `video_fingerprints` | 353 | Multi-offset 64-bit `dHash` (25%/50%/75%) + horizontal flip pairs |
| `human_validation_template` | 200 | **Empty** stratified template for double-blind human annotation (Cohen's κ) |

## Usage
```python
from datasets import load_dataset
ds = load_dataset("cetha/shortvideometa-58k", "clips_58k", split="train")
print(len(ds), ds[0])
```

## Privacy Guarantee
Zero video pixels, zero audio tracks, zero raw OCR strings, zero URLs/paths/emails. All IDs are truncated salted SHA-256 pseudonyms verified fail-closed (`0` leaks across all exported tables).

## Citation
```bibtex
@dataset{nguyen_2026_shortvideometa58k,
  author    = {Nguyen, Hieu},
  title     = {ShortVideoMeta-58K \& Cross-Platform Wrapper Provenance Benchmark},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25677568},
  url       = {https://doi.org/10.5281/zenodo.25677568}
}
```
