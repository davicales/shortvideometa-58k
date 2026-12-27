"""
Short-Video Provenance & Wrapper Auditor — Hugging Face Space Demo (ZeroGPU-ready).
Computes 64-bit dHash, horizontal-flip dHash, Hamming distance comparison,
and heuristic letterbox/wrapper content-area ratio on uploaded video frames.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
import gradio as gr

try:
    import spaces
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:0{(hash_size * hash_size) // 4}x}"


def hamming_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def estimate_content_box(img: Image.Image, border_tol: float = 16.0) -> tuple[float, tuple[int, int, int, int]]:
    """Estimate active content bounding box against uniform wrapper/letterbox borders."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    row_std = arr.std(axis=(1, 2))
    col_std = arr.std(axis=(0, 2))
    rows = np.where(row_std > border_tol)[0]
    cols = np.where(col_std > border_tol)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 1.0, (0, 0, w, h)
    y1, y2 = int(rows[0]), int(rows[-1]) + 1
    x1, x2 = int(cols[0]), int(cols[-1]) + 1
    area_frac = ((x2 - x1) * (y2 - y1)) / float(w * h)
    return round(area_frac, 4), (x1, y1, x2, y2)


@gpu_decorator
def analyze_pair(img_a: Image.Image, img_b: Image.Image | None = None) -> tuple[str, Image.Image | None]:
    if img_a is None:
        return "Please upload Frame A.", None
    ha = compute_dhash(img_a)
    ha_flip = compute_dhash(img_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    self_flip_dist = hamming_hex(ha, ha_flip)
    area_a, box_a = estimate_content_box(img_a)
    cropped = img_a.crop(box_a)

    lines = [
        f"### Frame A Audit",
        f"- **Resolution:** `{img_a.width} × {img_a.height}`",
        f"- **dHash (64-bit):** `{ha}`",
        f"- **dHash Flip (64-bit):** `{ha_flip}`",
        f"- **Self-Flip Hamming Distance:** `{self_flip_dist} / 64` bits",
        f"- **Estimated Active Content Area:** `{area_a * 100:.1f}%` (wrapper/border ≈ `{(1 - area_a) * 100:.1f}%`)",
        f"- **Active Box:** `{box_a}`",
    ]
    if img_b is not None:
        hb = compute_dhash(img_b)
        d_raw = hamming_hex(ha, hb)
        d_flip = hamming_hex(ha_flip, hb)
        best = min(d_raw, d_flip)
        verdict = (
            "Likely Near-Duplicate (Direct)" if d_raw <= 10
            else "Likely Near-Duplicate (Mirror-Flip Evasion)" if d_flip <= 10
            else "Distinct Visual Content"
        )
        lines += [
            "",
            "### Pairwise Provenance Comparison (Frame A vs Frame B)",
            f"- **Frame B dHash:** `{hb}`",
            f"- **Raw Hamming Distance:** `{d_raw} / 64` bits",
            f"- **Flip-Invariant Distance:** `{d_flip} / 64` bits",
            f"- **Minimum Distance:** `{best} / 64` bits → **{verdict}**",
        ]
    return "\n".join(lines), cropped


with gr.Blocks(title="Short-Video Provenance & Wrapper Auditor") as demo:
    gr.Markdown(
        "# Short-Video Provenance & Wrapper Auditor\n"
        "Companion demo for **ShortVideoMeta-58K** and the **Cross-Platform Wrapper Taxonomy** study. "
        "Test flip-resistant 64-bit `dHash` deduplication and wrapper/letterbox content-area estimation."
    )
    with gr.Row():
        in_a = gr.Image(type="pil", label="Frame A (Required)")
        in_b = gr.Image(type="pil", label="Frame B (Optional — Compare for Re-Upload / Flip)")
    btn = gr.Button("Analyze Frame(s)", variant="primary")
    with gr.Row():
        out_md = gr.Markdown()
        out_crop = gr.Image(type="pil", label="Estimated Unframed Content Region (Frame A)")
    btn.click(analyze_pair, inputs=[in_a, in_b], outputs=[out_md, out_crop])

if __name__ == "__main__":
    demo.launch()
