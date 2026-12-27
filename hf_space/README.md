---
title: Short-Video Provenance & Wrapper Auditor
emoji: 🎬
colorFrom: blue
colorTo: slate
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: mit
short_description: Flip-invariant dHash & wrapper crop auditor
---

# Short-Video Provenance & Wrapper Auditor

Companion interactive demo for **ShortVideoMeta-58K** and the **Cross-Platform Wrapper Taxonomy** study by **Hieu Nguyen** ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)).

- **Zenodo DOI (`v1.0.0`):** [`10.5281/zenodo.25677568`](https://doi.org/10.5281/zenodo.25677568)
- **Dataset & Preprints:** https://github.com/davicales/shortvideometa-58k
- **Minimal Python CLI (`svpk`):** https://github.com/davicales/short-video-provenance-kit

## What It Does
1. Computes 64-bit `dHash` and horizontally flipped `dHash_flip` for uploaded frame(s).
2. Measures Hamming distance to detect both direct duplicates and mirror-flip evasion (`median 30/64 bits` under naive unflipped `dHash`).
3. Estimates the active video content bounding box inside static wrappers or letterbox bars (`~40%` median non-content framing across 51 profiled channel recipes).
