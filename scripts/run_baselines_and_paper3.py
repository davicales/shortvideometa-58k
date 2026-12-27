"""
Reproducible Empirical Baseline & Ablation Suite (100% Real Data, Zero Mock Labels).

Runs three concrete experiments on strictly anonymized ecosystem artifacts:
  Experiment A — Overlay Salvageability Classification (ShortVideoMeta-58K, N=58,714):
      5-fold stratified CV comparing Dummy, LogisticRegression, and HistGradientBoosting
      under two feature regimes: (1) geometry-free metadata only, (2) full OCR geometry
      metadata (excluding direct label-leaking flags). Reports macro-F1, balanced accuracy,
      accuracy, and confusion matrix.
  Experiment B — Perceptual Hash Robustness Benchmark (200 deterministic synthetic frames):
      Compares dHash (64-bit), dual-orientation dHash (min of raw & horizontal flip),
      aHash (64-bit), and DCT pHash (64-bit) across 6 attack families: direct copy,
      mirror flip, brightness shift, JPEG compression (q=25), center crop (10%), and
      Gaussian blur (r=2). Reports median Hamming distance, Recall@FPR=1%, and ROC-AUC.
  Experiment C — Operational Reliability & Guard Audit (Paper 3 empirical dataset):
      Aggregates strictly anonymized metrics from:
        - logs/gemini_usage.jsonl (latency, status, cache hit rate, model mix)
        - logs/gemini_guard.sqlite (cache / budget / circuit breaker counts)
        - AutoReviewEngine/database/gateway_tasks.db (3,426 task outcomes & action classes)
        - data/butler_ledger.db (665 pipeline events & fail-closed PREFLIGHT block rate)
      Outputs anonymized CSV + JSON metrics + 300-DPI figures.

Also generates an EMPTY 200-sample human validation annotation template CSV
(never fabricates human labels).
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy.fftpack import dct
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"C:\Users\huyen\Downloads\Tool")
OUT_DIR = ROOT / "research_publications"
DATA_DIR = OUT_DIR / "datasets"
FIG_DIR = OUT_DIR / "figures"
RES_DIR = OUT_DIR / "results"

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def compute_dhash_bits(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)


def compute_ahash_bits(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((8, 8), Image.Resampling.LANCZOS), dtype=np.float32)
    return (g >= g.mean()).flatten().astype(np.uint8)


def compute_phash_bits(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    c = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    med = np.median(c.flatten()[1:])
    return (c > med).flatten().astype(np.uint8)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def run_experiment_a() -> dict:
    df = pd.read_parquet(DATA_DIR / "shortvideometa_58k_clips.parquet")
    # 3-class salvageability target derived cleanly from rescue_action (non-circular metadata test)
    def map_target(act: str) -> str:
        a = str(act or "").lower()
        if a == "none":
            return "clean_none"
        if a == "unrescuable":
            return "fatal_discard"
        return "salvageable"

    df["target"] = df["rescue_action"].apply(map_target)
    df["orient_code"] = df["orientation"].astype("category").cat.codes
    df["tone_code"] = df["color_tone"].astype("category").cat.codes
    df["bright_code"] = df["brightness"].astype("category").cat.codes
    df["motion_code"] = df["motion_intensity"].astype("category").cat.codes

    feats_meta_only = ["duration_sec", "orient_code", "is_cropped", "tone_code", "bright_code", "motion_code"]
    feats_with_ocr = feats_meta_only + ["watermark_box_count", "watermark_area_frac", "watermark_mean_score", "watermark_mean_center_y"]

    y = df["target"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {"n_samples": int(len(df)), "class_counts": {k: int(v) for k, v in pd.Series(y).value_counts().items()}, "models": {}}

    configs = [
        ("Dummy (Most Frequent)", feats_meta_only, lambda: DummyClassifier(strategy="most_frequent")),
        ("LogReg (No OCR Geom)", feats_meta_only, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))),
        ("HistGB (No OCR Geom)", feats_meta_only, lambda: HistGradientBoostingClassifier(max_iter=120, max_depth=6, random_state=42)),
        ("LogReg (+ OCR Geom)", feats_with_ocr, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=400))),
        ("HistGB (+ OCR Geom)", feats_with_ocr, lambda: HistGradientBoostingClassifier(max_iter=120, max_depth=6, random_state=42)),
    ]

    for label, cols, factory in configs:
        X = df[cols].fillna(-1.0).values
        f1s, bas, accs = [], [], []
        for tr, te in skf.split(X, y):
            clf = factory()
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            f1s.append(f1_score(y[te], pred, average="macro"))
            bas.append(balanced_accuracy_score(y[te], pred))
            accs.append(accuracy_score(y[te], pred))
        results["models"][label] = {
            "n_features": len(cols),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s)), 4),
            "balanced_acc_mean": round(float(np.mean(bas)), 4),
            "accuracy_mean": round(float(np.mean(accs)), 4),
        }

    # Export EMPTY 200-sample stratified human validation template (zero fake human labels!)
    sample_parts = []
    for cls, grp in df.groupby("target"):
        n_take = min(len(grp), 67 if cls != "clean_none" else 66)
        sample_parts.append(grp.sample(n=n_take, random_state=42))
    hv = pd.concat(sample_parts, ignore_index=True)[
        ["clip_uid", "orientation", "duration_sec", "watermark_box_count", "watermark_area_frac", "watermark_mean_center_y"]
    ].copy()
    hv["annotator_1_label"] = ""
    hv["annotator_2_label"] = ""
    hv["adjudicated_label"] = ""
    hv["notes"] = ""
    hv.to_csv(DATA_DIR / "human_validation_template_200.csv", index=False)
    results["human_validation_template_rows"] = int(len(hv))

    # Plot Fig 7: Baseline Macro-F1 & Balanced Accuracy comparison
    names = list(results["models"].keys())
    mf1 = [results["models"][n]["macro_f1_mean"] for n in names]
    mba = [results["models"][n]["balanced_acc_mean"] for n in names]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    b1 = ax.bar(x - w / 2, mf1, w, label="Macro-F1 (5-fold CV)", color=PALETTE[0])
    b2 = ax.bar(x + w / 2, mba, w, label="Balanced Accuracy", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=14, ha="right", fontsize=8.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Overlay Salvageability Baseline & OCR-Geometry Ablation (N=58,714)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.3)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG_DIR / "fig7_baseline_salvageability_ablation.png")
    fig.savefig(FIG_DIR / "fig7_baseline_salvageability_ablation.pdf")
    plt.close(fig)
    return results


def _make_synthetic_frame(seed: int, size: tuple[int, int] = (180, 240)) -> Image.Image:
    rng = np.random.default_rng(seed)
    h, w = size
    # Asymmetric structured scene (gradients + random geometric blocks + low-freq waves)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, np.pi)
    base = 128 + 60 * np.sin((xx * np.cos(angle) + yy * np.sin(angle)) / rng.uniform(18, 45))
    arr = np.stack([
        np.clip(base + rng.normal(0, 6, (h, w)) + xx * rng.uniform(-0.3, 0.3), 0, 255),
        np.clip(base * rng.uniform(0.7, 1.1) + yy * rng.uniform(-0.25, 0.25), 0, 255),
        np.clip(255 - base * 0.6 + rng.normal(0, 8, (h, w)), 0, 255),
    ], axis=-1).astype(np.uint8)
    # Add 5 asymmetric rectangles
    for _ in range(5):
        y1 = int(rng.integers(0, h - 30))
        x1 = int(rng.integers(0, w - 30))
        dy = int(rng.integers(18, 65))
        dx = int(rng.integers(18, 65))
        arr[y1:min(h, y1 + dy), x1:min(w, x1 + dx)] = rng.integers(0, 255, 3, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _apply_attack(img: Image.Image, attack: str) -> Image.Image:
    if attack == "direct":
        return img.copy()
    if attack == "mirror_flip":
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if attack == "brightness_1.3":
        return ImageEnhance.Brightness(img).enhance(1.3)
    if attack == "jpeg_q25":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if attack == "crop_10pct":
        w, h = img.size
        dx, dy = int(w * 0.05), int(h * 0.05)
        return img.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.Resampling.LANCZOS)
    if attack == "blur_r2":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    raise ValueError(attack)


def run_experiment_b() -> dict:
    n_frames = 200
    frames = [_make_synthetic_frame(1000 + i) for i in range(n_frames)]
    attacks = ["direct", "mirror_flip", "brightness_1.3", "jpeg_q25", "crop_10pct", "blur_r2"]
    hashers = {
        "dHash": (compute_dhash_bits, False),
        "dHash_flip": (compute_dhash_bits, True),
        "aHash": (compute_ahash_bits, False),
        "pHash": (compute_phash_bits, False),
        "pHash_flip": (compute_phash_bits, True),
    }

    orig_hashes = {h: [fn(im) for im in frames] for h, (fn, _) in hashers.items()}
    orig_flip_hashes = {
        h: [fn(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)) for im in frames]
        for h, (fn, flip_inv) in hashers.items() if flip_inv
    }

    # Build negative pairs (random non-matching pairs)
    rng = np.random.default_rng(7)
    neg_pairs = [(int(i), int((i + rng.integers(1, n_frames)) % n_frames)) for i in range(n_frames)]

    out = {"n_frames": n_frames, "attacks": attacks, "metrics": {}}
    for h_name, (fn, flip_inv) in hashers.items():
        neg_dists = []
        for i, j in neg_pairs:
            d = hamming(orig_hashes[h_name][i], orig_hashes[h_name][j])
            if flip_inv:
                d = min(d, hamming(orig_flip_hashes[h_name][i], orig_hashes[h_name][j]))
            neg_dists.append(d)
        neg_arr = np.asarray(neg_dists, dtype=np.float32)
        fpr1_thresh = float(np.percentile(neg_arr, 1))
        out["metrics"][h_name] = {"neg_median_dist": float(np.median(neg_arr)), "fpr1_threshold": round(fpr1_thresh, 2), "by_attack": {}}
        for atk in attacks:
            pos_dists = []
            for i, im in enumerate(frames):
                ah = fn(_apply_attack(im, atk))
                d = hamming(orig_hashes[h_name][i], ah)
                if flip_inv:
                    d = min(d, hamming(orig_flip_hashes[h_name][i], ah))
                pos_dists.append(d)
            pos_arr = np.asarray(pos_dists, dtype=np.float32)
            labels = np.concatenate([np.ones(len(pos_arr)), np.zeros(len(neg_arr))])
            scores = -np.concatenate([pos_arr, neg_arr])
            auc = float(roc_auc_score(labels, scores))
            rec = float(np.mean(pos_arr <= fpr1_thresh))
            out["metrics"][h_name]["by_attack"][atk] = {
                "pos_median_dist": float(np.median(pos_arr)),
                "roc_auc": round(auc, 4),
                "recall_at_fpr1": round(rec, 4),
            }

    # Plot Fig 8: Heatmap of ROC-AUC & Recall@FPR=1% across hashers x attacks
    h_names = list(hashers.keys())
    mat_auc = np.array([[out["metrics"][h]["by_attack"][a]["roc_auc"] for a in attacks] for h in h_names])
    mat_med = np.array([[out["metrics"][h]["by_attack"][a]["pos_median_dist"] for a in attacks] for h in h_names])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8))
    im0 = axes[0].imshow(mat_auc, vmin=0.45, vmax=1.0, cmap="YlGnBu", aspect="auto")
    axes[0].set_xticks(range(len(attacks)))
    axes[0].set_xticklabels([a.replace("_", "\n") for a in attacks], fontsize=8)
    axes[0].set_yticks(range(len(h_names)))
    axes[0].set_yticklabels(h_names, fontsize=8.5)
    axes[0].set_title("(a) ROC-AUC Under Attack (n=200 pairs)")
    for i in range(len(h_names)):
        for j in range(len(attacks)):
            val = mat_auc[i, j]
            axes[0].text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.6, color="white" if val > 0.78 else "black")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(mat_med, vmin=0, vmax=35, cmap="OrRd", aspect="auto")
    axes[1].set_xticks(range(len(attacks)))
    axes[1].set_xticklabels([a.replace("_", "\n") for a in attacks], fontsize=8)
    axes[1].set_yticks(range(len(h_names)))
    axes[1].set_yticklabels(h_names, fontsize=8.5)
    axes[1].set_title("(b) Median Positive Hamming Dist (bits/64)")
    for i in range(len(h_names)):
        for j in range(len(attacks)):
            val = mat_med[i, j]
            axes[1].text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.6, color="white" if val > 20 else "black")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_hash_robustness_benchmark.png")
    fig.savefig(FIG_DIR / "fig8_hash_robustness_benchmark.pdf")
    plt.close(fig)
    return out


def run_experiment_c() -> dict:
    """Paper 3 empirical dataset: strictly anonymized operational reliability & LLM guard stats."""
    usage_path = ROOT / "logs" / "gemini_usage.jsonl"
    rows = []
    for line in usage_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            rows.append({
                "model_family": str(obj.get("model") or "unknown").strip()[:32],
                "status": str(obj.get("status") or "unknown").lower().strip()[:24],
                "elapsed_sec": round(float(obj.get("elapsed") or 0.0), 3),
                "cache_hit": int(bool(obj.get("cache_hit"))),
                "caller_role": str(obj.get("caller") or "unknown").lower().strip()[:24],
            })
        except Exception:
            pass
    u_df = pd.DataFrame(rows)
    u_df.to_csv(DATA_DIR / "llm_gateway_usage_anonymized.csv", index=False)

    # Guard DB counts
    g_con = sqlite3.connect(f"file:{ROOT / 'logs' / 'gemini_guard.sqlite'}?mode=ro", uri=True)
    guard_counts = {
        "response_cache": int(g_con.execute("SELECT COUNT(*) FROM response_cache").fetchone()[0]),
        "daily_budget_rows": int(g_con.execute("SELECT COUNT(*) FROM daily_budget").fetchone()[0]),
        "circuit_state_rows": int(g_con.execute("SELECT COUNT(*) FROM circuit_state").fetchone()[0]),
    }
    g_con.close()

    # Gateway tasks DB (pure aggregate counts — ZERO channel keys/profiles/payloads!)
    gw_con = sqlite3.connect(f"file:{ROOT / 'AutoReviewEngine' / 'database' / 'gateway_tasks.db'}?mode=ro", uri=True)
    gw_by_status = dict(gw_con.execute("SELECT status, COUNT(*) FROM gateway_tasks GROUP BY status").fetchall())
    gw_by_action = gw_con.execute(
        "SELECT action, status, COUNT(*) FROM gateway_tasks GROUP BY action, status"
    ).fetchall()
    gw_con.close()
    gw_act_df = pd.DataFrame(gw_by_action, columns=["action", "status", "count"])
    gw_act_df.to_csv(DATA_DIR / "gateway_task_outcomes_agg.csv", index=False)

    # Butler ledger events (pure stage x status aggregates)
    bl_con = sqlite3.connect(f"file:{ROOT / 'data' / 'butler_ledger.db'}?mode=ro", uri=True)
    bl_rows = bl_con.execute("SELECT stage, status, COUNT(*) FROM pipeline_events GROUP BY stage, status").fetchall()
    bl_con.close()
    bl_df = pd.DataFrame(bl_rows, columns=["stage", "status", "count"])
    bl_df.to_csv(DATA_DIR / "preflight_pipeline_events_agg.csv", index=False)

    # Compute latency & status summary
    status_counts = {str(k): int(v) for k, v in u_df["status"].value_counts().items()}
    ok_lat = u_df.loc[u_df["status"].isin(["ok", "success"]), "elapsed_sec"]
    err_lat = u_df.loc[u_df["status"].isin(["error", "fail", "timeout"]), "elapsed_sec"]
    model_counts = {str(k): int(v) for k, v in u_df["model_family"].value_counts().head(8).items()}

    # Plot Fig 9: Operational Reliability Overview (LLM gateway status/latency, Gateway tasks, Preflight blocks)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.7))
    sc_s = u_df["status"].value_counts()
    axes[0].barh(sc_s.index[::-1], sc_s.values[::-1], color=PALETTE[0], height=0.6)
    axes[0].set_title(f"(a) LLM/Vision Calls (N={len(u_df)})")
    axes[0].set_xlabel("Requests")
    for i, v in enumerate(sc_s.values[::-1]):
        axes[0].text(v + max(sc_s.values) * 0.02, i, f"{v} ({v/len(u_df)*100:.1f}%)", va="center", fontsize=7.6)
    axes[0].set_xlim(0, max(sc_s.values) * 1.32)

    gw_s = pd.Series(gw_by_status).sort_values()
    axes[1].barh([str(k) for k in gw_s.index], gw_s.values, color=PALETTE[2], height=0.6)
    axes[1].set_title(f"(b) Browser Gateway Tasks (N={sum(gw_by_status.values()):,})")
    axes[1].set_xlabel("Tasks")
    for i, v in enumerate(gw_s.values):
        axes[1].text(v + gw_s.max() * 0.02, i, f"{v:,}", va="center", fontsize=7.6)
    axes[1].set_xlim(0, gw_s.max() * 1.24)

    pf = bl_df[bl_df["stage"] == "PREFLIGHT"].sort_values("count")
    axes[2].barh(pf["status"], pf["count"], color=PALETTE[1], height=0.58)
    axes[2].set_title(f"(c) Fail-Closed Preflight Gate (n={int(pf['count'].sum())})")
    axes[2].set_xlabel("Events")
    for i, v in enumerate(pf["count"].values):
        axes[2].text(v + pf["count"].max() * 0.02, i, f"{int(v)}", va="center", fontsize=7.8)
    axes[2].set_xlim(0, pf["count"].max() * 1.22)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_operational_reliability_audit.png")
    fig.savefig(FIG_DIR / "fig9_operational_reliability_audit.pdf")
    plt.close(fig)

    return {
        "llm_usage_n": int(len(u_df)),
        "llm_status_counts": status_counts,
        "llm_cache_hit_pct": round(float(u_df["cache_hit"].mean() * 100), 2),
        "llm_ok_latency_median_sec": round(float(ok_lat.median()), 2) if len(ok_lat) else None,
        "llm_ok_latency_p90_sec": round(float(np.percentile(ok_lat, 90)), 2) if len(ok_lat) else None,
        "llm_err_latency_median_sec": round(float(err_lat.median()), 2) if len(err_lat) else None,
        "llm_model_counts": model_counts,
        "guard_counts": guard_counts,
        "gateway_tasks_total": int(sum(gw_by_status.values())),
        "gateway_status_counts": {str(k): int(v) for k, v in gw_by_status.items()},
        "preflight_total": int(pf["count"].sum()),
        "preflight_by_status": {str(r["status"]): int(r["count"]) for _, r in pf.iterrows()},
    }


def main() -> None:
    exp_a = run_experiment_a()
    exp_b = run_experiment_b()
    exp_c = run_experiment_c()
    out = {"experiment_a_salvageability": exp_a, "experiment_b_hash_robustness": exp_b, "experiment_c_operational_reliability": exp_c}
    (RES_DIR / "baselines_and_reliability.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DONE! Saved baselines_and_reliability.json + Fig 7, 8, 9.")
    print("EXP A:", json.dumps(exp_a["models"], indent=2))
    print("EXP B dHash vs dHash_flip mirror_flip:", json.dumps({
        h: exp_b["metrics"][h]["by_attack"]["mirror_flip"] for h in ("dHash", "dHash_flip", "pHash", "pHash_flip")
    }, indent=2))
    print("EXP C summary:", json.dumps({k: exp_c[k] for k in ("llm_usage_n", "llm_status_counts", "llm_cache_hit_pct", "llm_ok_latency_median_sec", "gateway_tasks_total", "preflight_total")}, indent=2))


if __name__ == "__main__":
    main()
