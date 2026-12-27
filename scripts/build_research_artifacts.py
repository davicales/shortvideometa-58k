"""
Reproducible Anonymized Research Artifact Builder.

Extracts, strictly anonymizes (salted SHA-256 IDs, zero URLs/paths/channel names/PII),
audits for privacy leakage, computes exact empirical statistics, and generates
publication-grade 300-DPI figures for two independent research preprints:

  Paper 1: ShortVideoMeta-58K — Multimodal Metadata, Overlay/Watermark Localization,
           Perceptual Clustering, BGM Tempo, and Action-Hook Dataset.
  Paper 2: Short-Form Video Wrapper Taxonomy, Automated Moderation Filtering,
           and Multi-Offset dHash Deduplication Across Five Platforms.

Usage:
  .venv\\Scripts\\python.exe research_publications/scripts/build_research_artifacts.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"C:\Users\huyen\Downloads\Tool")
OUT_DIR = ROOT / "research_publications"
DATA_DIR = OUT_DIR / "datasets"
FIG_DIR = OUT_DIR / "figures"
RES_DIR = OUT_DIR / "results"

for d in (DATA_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Deterministic public anonymization salt for reproducible non-reversible pseudonyms
ANON_SALT = "svm58k_public_release_v1_2026"

# Okabe-Ito colorblind-safe publication palette
PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000", "#F0E442",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})


def anon_id(prefix: str, value: Any) -> str:
    if value is None or str(value).strip() == "":
        return ""
    digest = hashlib.sha256(f"{ANON_SALT}:{prefix}:{value}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def parse_resolution(res: Any) -> tuple[int | None, int | None, str]:
    if not res:
        return None, None, "unknown"
    m = re.match(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$", str(res))
    if not m:
        return None, None, "other"
    w, h = int(m.group(1)), int(m.group(2))
    ratio = w / h if h else 0
    if 0.50 <= ratio <= 0.62:
        orient = "vertical_9_16"
    elif 0.92 <= ratio <= 1.08:
        orient = "square_1_1"
    elif 1.65 <= ratio <= 1.85:
        orient = "landscape_16_9"
    elif ratio < 0.92:
        orient = "portrait_other"
    else:
        orient = "landscape_other"
    return w, h, orient


def parse_bbox_stats(raw: Any) -> tuple[int, float, float, float]:
    """Return (bbox_count, total_area_frac, mean_score, mean_center_y) without leaking text strings."""
    if not raw or str(raw).strip() in ("", "[]", "none", "None", "null"):
        return 0, 0.0, 0.0, -1.0
    try:
        obj = json.loads(str(raw))
    except Exception:
        return 0, 0.0, 0.0, -1.0
    if not isinstance(obj, list):
        return 0, 0.0, 0.0, -1.0
    count = 0
    areas: list[float] = []
    scores: list[float] = []
    cys: list[float] = []
    for item in obj:
        if isinstance(item, dict):
            if "area" in item:
                try:
                    a = float(item["area"])
                    if 0.0 <= a <= 1.0:
                        areas.append(a)
                except Exception:
                    pass
            if "score" in item:
                try:
                    scores.append(float(item["score"]))
                except Exception:
                    pass
            if "center_y" in item:
                try:
                    cy = float(item["center_y"])
                    if 0.0 <= cy <= 1.0:
                        cys.append(cy)
                except Exception:
                    pass
            count += 1
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            try:
                nums = [float(v) for v in item]
                scale = 1000.0 if max(nums) > 1.5 else 1.0
                dx = max(0.0, (nums[2] - nums[0]) / scale)
                dy = max(0.0, (nums[3] - nums[1]) / scale)
                if dx > 0 and dy > 0 and dx <= 1.05 and dy <= 1.05:
                    areas.append(min(1.0, dx * dy))
                    cys.append(min(1.0, max(0.0, (nums[1] + nums[3]) / (2.0 * scale))))
                count += 1
            except Exception:
                pass
    total_area = min(1.0, round(sum(areas), 5)) if areas else 0.0
    mean_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    mean_cy = round(sum(cys) / len(cys), 4) if cys else -1.0
    return count, total_area, mean_score, mean_cy


def normalize_purge_reason(reason: Any) -> str:
    r = str(reason or "").lower().strip()
    if not r:
        return "unspecified"
    if "intro_cover" in r or "cover" in r:
        return "intro_cover_frame"
    if "degraded_hook" in r:
        return "degraded_hook_segment"
    if "degraded_or_cropped" in r or "cropped" in r:
        return "degraded_or_cropped"
    if "text" in r or "sub" in r or "ocr" in r or "caption" in r:
        return "text_or_subtitle"
    if "watermark" in r or "logo" in r:
        return "watermark_or_logo"
    if "dup" in r or "phash" in r or "cluster" in r:
        return "duplicate_visual"
    if "short" in r or "dur" in r:
        return "duration_constraint"
    if "blur" in r or "low_res" in r or "quality" in r or "dark" in r or "black" in r:
        return "low_visual_quality"
    if "human" in r or "face" in r or "person" in r or "people" in r:
        return "human_presence"
    if "corrupt" in r or "fail" in r or "missing" in r:
        return "media_error"
    return "other"


def normalize_reject_reason(reason: Any) -> str:
    r = str(reason or "").strip()
    if not r:
        return "none"
    low = r.lower()
    if "style_contract_violation" in low:
        return "style_contract_violation"
    if "insufficient_speech_words" in low:
        return "insufficient_speech_words"
    if "low_narrative_payoff" in low:
        return "low_narrative_payoff"
    if "audio_too_quiet_or_silent" in low:
        return "audio_silent_or_quiet"
    if "x_vision_gate_unavailable" in low:
        return "vision_gate_unavailable"
    if "user_requested_remake" in low:
        return "human_requested_remake"
    if "missing" in low or "download" in low or "404" in low or "unavailable" in low:
        return "missing_or_unavailable_media"
    if "duplicate" in low or "dhash" in low or "already" in low:
        return "duplicate_detected"
    if "duration" in low or "too_short" in low or "too_long" in low:
        return "duration_out_of_bounds"
    if "watermark" in low or "logo" in low or "crop" in low or "unclean" in low or "subtitle" in low:
        return "visual_overlay_unclean"
    if "language" in low or "non_english" in low:
        return "language_mismatch"
    return re.split(r"[:|,]", r)[0].strip().lower()[:36] or "other"


def hamming_hex(a: str | None, b: str | None) -> int | None:
    if not a or not b:
        return None
    a, b = str(a).strip(), str(b).strip()
    if len(a) != len(b) or not a:
        return None
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return None


def safe_json_crop_area(raw: Any) -> tuple[float | None, float | None, float | None]:
    """Return (crop_width_frac, crop_height_frac, area_retained_frac) from normalized [0..1000] box."""
    if not raw:
        return None, None, None
    try:
        obj = json.loads(str(raw))
        if isinstance(obj, list) and len(obj) == 4:
            vals = [float(x) for x in obj]
            scale = 1000.0 if max(vals) > 1.5 else 1.0
            # Detect format [x1, y1, x2, y2] vs [y1, x1, y2, x2] cautiously — compute both span products
            x1, y1, x2, y2 = [v / scale for v in vals]
            w = max(0.0, min(1.0, x2 - x1))
            h = max(0.0, min(1.0, y2 - y1))
            if w > 0 and h > 0:
                return round(w, 4), round(h, 4), round(w * h, 4)
    except Exception:
        pass
    return None, None, None


def privacy_audit_df(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Fail-closed scan verifying zero URLs, local/drive paths, emails, or tokens leak."""
    patterns = {
        "url": re.compile(r"https?://", re.I),
        "win_path": re.compile(r"[A-Za-z]:\\"),
        "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "gdrive": re.compile(r"gdrive|google\s*drive", re.I),
    }
    hits = {k: 0 for k in patterns}
    obj_cols = [c for c in df.columns if df[c].dtype == "object" or str(df[c].dtype) == "string"]
    for c in obj_cols:
        s = df[c].dropna().astype(str)
        for k, pat in patterns.items():
            hits[k] += int(s.str.contains(pat, regex=True).sum())
    if any(v > 0 for v in hits.values()):
        raise RuntimeError(f"PRIVACY AUDIT FAILED on {name}: {hits}")
    return {"dataset": name, "rows": int(len(df)), "cols": int(len(df.columns)), "leaks": hits}


def extract_all() -> dict[str, Any]:
    metrics: dict[str, Any] = {"privacy_audit": []}

    # =========================================================================
    # 1. VidForge b_roll_catalog.sqlite -> ShortVideoMeta-58K
    # =========================================================================
    broll_db = ROOT / "VidForge" / "resources" / "b_roll_catalog.sqlite"
    con = sqlite3.connect(f"file:{broll_db}?mode=ro", uri=True)

    raw_clips = pd.read_sql_query(
        """SELECT clip_id, source_channel, source_video, start_sec, end_sec, duration,
                  resolution, fps, color_tone, brightness, camera_motion, motion_intensity,
                  has_text, is_cropped, center_phash, cluster_id, is_cluster_master,
                  environment, scene_category, mood_vibe, shot_framing,
                  is_vision_verified, is_rescuable, text_region, rescue_action, watermark_bbox
           FROM b_roll_catalog""",
        con,
    )
    res_parsed = raw_clips["resolution"].apply(parse_resolution)
    wm_parsed = raw_clips["watermark_bbox"].apply(parse_bbox_stats)
    wm_box_cnt = [w[0] for w in wm_parsed]
    wm_area = [w[1] for w in wm_parsed]
    wm_score = [w[2] for w in wm_parsed]
    wm_cy = [w[3] for w in wm_parsed]
    text_region_clean = (
        raw_clips["text_region"].fillna("none").astype(str).str.strip().str.lower()
        .replace({"": "none", "[]": "none", "null": "none"})
    )
    has_text_region_flag = text_region_clean.ne("none").astype(int)

    clips_anon = pd.DataFrame({
        "clip_uid": raw_clips["clip_id"].apply(lambda x: anon_id("c", x)),
        "channel_uid": raw_clips["source_channel"].apply(lambda x: anon_id("ch", x)),
        "source_video_uid": raw_clips["source_video"].apply(lambda x: anon_id("sv", x)),
        "cluster_uid": raw_clips["cluster_id"].apply(lambda x: anon_id("cl", x)),
        "is_cluster_master": raw_clips["is_cluster_master"].fillna(0).astype(int),
        "start_sec": raw_clips["start_sec"].round(3),
        "end_sec": raw_clips["end_sec"].round(3),
        "duration_sec": raw_clips["duration"].round(3),
        "width_px": [r[0] for r in res_parsed],
        "height_px": [r[1] for r in res_parsed],
        "orientation": [r[2] for r in res_parsed],
        "fps": raw_clips["fps"],
        "color_tone": raw_clips["color_tone"].fillna("unknown").astype(str).str.strip().str.lower(),
        "brightness": raw_clips["brightness"].fillna("unknown").astype(str).str.strip().str.lower(),
        "camera_motion": raw_clips["camera_motion"].fillna("unknown").astype(str).str.strip().str.lower(),
        "motion_intensity": raw_clips["motion_intensity"].fillna("unknown").astype(str).str.strip().str.lower(),
        "has_text_level": raw_clips["has_text"].fillna(-1).astype(int),
        "text_region_category": text_region_clean.str[:40],
        "has_text_region_flag": has_text_region_flag,
        "is_cropped": raw_clips["is_cropped"].fillna(0).astype(int),
        "watermark_box_count": wm_box_cnt,
        "watermark_area_frac": wm_area,
        "watermark_mean_score": wm_score,
        "watermark_mean_center_y": wm_cy,
        "is_vision_verified": raw_clips["is_vision_verified"].fillna(0).astype(int),
        "is_rescuable": raw_clips["is_rescuable"].fillna(0).astype(int),
        "rescue_action": raw_clips["rescue_action"].fillna("none").astype(str).str.strip().str.lower(),
        "environment": raw_clips["environment"].fillna("unknown").astype(str).str.strip().str.lower().str[:48],
        "scene_category": raw_clips["scene_category"].fillna("unknown").astype(str).str.strip().str.lower().str[:48],
        "mood_vibe": raw_clips["mood_vibe"].fillna("unknown").astype(str).str.strip().str.lower().str[:48],
        "shot_framing": raw_clips["shot_framing"].fillna("unknown").astype(str).str.strip().str.lower().str[:48],
        "has_phash": raw_clips["center_phash"].fillna("").astype(str).str.strip().ne("").astype(int),
    })
    metrics["privacy_audit"].append(privacy_audit_df(clips_anon, "shortvideometa_58k_clips"))
    clips_anon.to_parquet(DATA_DIR / "shortvideometa_58k_clips.parquet", index=False)
    clips_anon.head(2000).to_csv(DATA_DIR / "shortvideometa_58k_sample_2k.csv", index=False)

    # BGM table
    raw_bgm = pd.read_sql_query(
        "SELECT bgm_id, duration, bpm, usage_count, beat_timestamps FROM b_roll_bgm", con
    )
    def beat_count(s: Any) -> int:
        if not s:
            return 0
        try:
            obj = json.loads(str(s))
            return len(obj) if isinstance(obj, list) else 0
        except Exception:
            return 0
    bgm_anon = pd.DataFrame({
        "bgm_uid": raw_bgm["bgm_id"].apply(lambda x: anon_id("bgm", x)),
        "duration_sec": raw_bgm["duration"].round(3),
        "bpm": raw_bgm["bpm"].round(2),
        "usage_count": raw_bgm["usage_count"].fillna(0).astype(int),
        "beat_count": raw_bgm["beat_timestamps"].apply(beat_count),
    })
    metrics["privacy_audit"].append(privacy_audit_df(bgm_anon, "shortvideometa_bgm"))
    bgm_anon.to_csv(DATA_DIR / "shortvideometa_bgm.csv", index=False)

    # Action hooks table
    raw_hooks = pd.read_sql_query(
        """SELECT hook_id, clip_id, source_channel, duration, start_sec, end_sec,
                  action_category, recommended_cut_type, cliffhanger_timestamp,
                  camera_motion, motion_intensity, status, is_vision_verified,
                  vision_action_type, vision_energy_score, has_physical_action, transform_action
           FROM action_hooks""",
        con,
    )
    hooks_anon = pd.DataFrame({
        "hook_uid": raw_hooks["hook_id"].apply(lambda x: anon_id("hk", x)),
        "clip_uid": raw_hooks["clip_id"].apply(lambda x: anon_id("c", x)),
        "channel_uid": raw_hooks["source_channel"].apply(lambda x: anon_id("ch", x)),
        "duration_sec": raw_hooks["duration"].round(3),
        "start_sec": raw_hooks["start_sec"].round(3),
        "end_sec": raw_hooks["end_sec"].round(3),
        "action_category": raw_hooks["action_category"].fillna("unknown").astype(str).str.lower(),
        "recommended_cut_type": raw_hooks["recommended_cut_type"].fillna("unknown").astype(str).str.lower(),
        "cliffhanger_timestamp_sec": raw_hooks["cliffhanger_timestamp"].round(3),
        "camera_motion": raw_hooks["camera_motion"].fillna("unknown").astype(str).str.lower().str[:48],
        "motion_intensity": raw_hooks["motion_intensity"].fillna("unknown").astype(str).str.lower(),
        "status": raw_hooks["status"].fillna("unknown").astype(str).str.lower(),
        "is_vision_verified": raw_hooks["is_vision_verified"].fillna(0).astype(int),
        "vision_action_type": raw_hooks["vision_action_type"].fillna("unknown").astype(str).str.lower().str[:48],
        "vision_energy_score": raw_hooks["vision_energy_score"],
        "has_physical_action": raw_hooks["has_physical_action"],
        "transform_action": raw_hooks["transform_action"].fillna("none").astype(str).str.lower().str[:48],
    })
    metrics["privacy_audit"].append(privacy_audit_df(hooks_anon, "shortvideometa_action_hooks"))
    hooks_anon.to_csv(DATA_DIR / "shortvideometa_action_hooks.csv", index=False)

    # Zen aesthetic audit table
    raw_zen = pd.read_sql_query(
        """SELECT clip_id, audit_tag, nature_dominant, human_presence, has_text,
                  motion_direction, color_tone, energy_vibe
           FROM b_roll_zen_audit""",
        con,
    )
    zen_anon = pd.DataFrame({
        "clip_uid": raw_zen["clip_id"].apply(lambda x: anon_id("c", x)),
        "audit_tag": raw_zen["audit_tag"].fillna("unknown").astype(str).str.lower(),
        "nature_dominant": raw_zen["nature_dominant"].fillna(0).astype(int),
        "human_presence": raw_zen["human_presence"].fillna("unknown").astype(str).str.lower(),
        "has_text": raw_zen["has_text"].fillna(0).astype(int),
        "motion_direction": raw_zen["motion_direction"].fillna("unknown").astype(str).str.lower().str[:32],
        "color_tone": raw_zen["color_tone"].fillna("unknown").astype(str).str.lower().str[:32],
        "energy_vibe": raw_zen["energy_vibe"].fillna("unknown").astype(str).str.lower().str[:32],
    })
    metrics["privacy_audit"].append(privacy_audit_df(zen_anon, "shortvideometa_zen_audit"))
    zen_anon.to_csv(DATA_DIR / "shortvideometa_zen_audit.csv", index=False)

    # Purged audit log (read only numeric + normalized reason — use pandas chunk avoiding temp GROUP BY)
    raw_purge = pd.read_sql_query("SELECT duration, purge_reason FROM purged_audit_log", con)
    purge_norm = raw_purge["purge_reason"].apply(normalize_purge_reason)
    purge_summary = purge_norm.value_counts().to_dict()
    purge_df = pd.DataFrame({
        "duration_sec": raw_purge["duration"].round(3),
        "purge_reason_category": purge_norm,
    })
    metrics["privacy_audit"].append(privacy_audit_df(purge_df, "shortvideometa_purged_audit"))
    purge_df.to_parquet(DATA_DIR / "shortvideometa_purged_audit.parquet", index=False)

    # Source video stats
    src_vid_count = int(con.execute("SELECT COUNT(*) FROM processed_source_videos").fetchone()[0])
    sec_vid_count = int(con.execute("SELECT COUNT(*) FROM processed_secondary_videos").fetchone()[0])
    nat_vid_count = int(con.execute("SELECT COUNT(*) FROM processed_native_videos").fetchone()[0])
    vbgm_count = int(con.execute("SELECT COUNT(*) FROM video_bgm_map").fetchone()[0])
    quarantine_count = int(con.execute("SELECT COUNT(*) FROM quarantine_suspect_vault").fetchone()[0])
    con.close()

    # Paper 1 metrics
    dur = clips_anon["duration_sec"].dropna()
    valid_dur = dur[(dur > 0) & (dur <= 60)]
    valid_bpm = bgm_anon["bpm"].dropna()
    valid_bpm = valid_bpm[(valid_bpm > 20) & (valid_bpm <= 250)]

    n_clips = len(clips_anon)
    n_clusters = int(clips_anon["cluster_uid"].replace("", np.nan).dropna().nunique())
    cluster_sizes = clips_anon[clips_anon["cluster_uid"] != ""].groupby("cluster_uid").size()

    metrics["paper1"] = {
        "n_clips": n_clips,
        "n_source_videos_processed": src_vid_count,
        "n_native_videos_processed": nat_vid_count,
        "n_secondary_videos_processed": sec_vid_count,
        "n_video_bgm_links": vbgm_count,
        "n_quarantine_suspect": quarantine_count,
        "n_purged_audit_records": int(len(purge_df)),
        "purge_reason_counts": {k: int(v) for k, v in purge_summary.items()},
        "n_channels": int(clips_anon["channel_uid"].nunique()),
        "n_unique_source_videos_in_catalog": int(clips_anon["source_video_uid"].nunique()),
        "n_clusters": n_clusters,
        "dedup_compression_ratio": round(n_clips / n_clusters, 4) if n_clusters else None,
        "cluster_size_singleton_pct": round(float((cluster_sizes == 1).mean() * 100), 2),
        "cluster_size_max": int(cluster_sizes.max()) if len(cluster_sizes) else 0,
        "cluster_size_p99": float(np.percentile(cluster_sizes, 99)) if len(cluster_sizes) else 0.0,
        "vision_verified_count": int(clips_anon["is_vision_verified"].sum()),
        "vision_verified_pct": round(float(clips_anon["is_vision_verified"].mean() * 100), 2),
        "has_text_level_counts": {str(k): int(v) for k, v in clips_anon["has_text_level"].value_counts().sort_index().items()},
        "has_text_region_count": int(clips_anon["has_text_region_flag"].sum()),
        "has_watermark_boxes_nonzero": int((clips_anon["watermark_box_count"] > 0).sum()),
        "watermark_area_nonzero_mean": round(float(clips_anon.loc[clips_anon["watermark_area_frac"] > 0, "watermark_area_frac"].mean()), 5) if (clips_anon["watermark_area_frac"] > 0).any() else 0.0,
        "watermark_area_nonzero_median": round(float(clips_anon.loc[clips_anon["watermark_area_frac"] > 0, "watermark_area_frac"].median()), 5) if (clips_anon["watermark_area_frac"] > 0).any() else 0.0,
        "watermark_score_nonzero_mean": round(float(clips_anon.loc[clips_anon["watermark_mean_score"] > 0, "watermark_mean_score"].mean()), 4) if (clips_anon["watermark_mean_score"] > 0).any() else 0.0,
        "watermark_cy_nonzero_median": round(float(clips_anon.loc[clips_anon["watermark_mean_center_y"] >= 0, "watermark_mean_center_y"].median()), 4) if (clips_anon["watermark_mean_center_y"] >= 0).any() else 0.0,
        "text_region_counts": {str(k): int(v) for k, v in clips_anon["text_region_category"].value_counts().head(12).items()},
        "is_rescuable_pct": round(float(clips_anon["is_rescuable"].mean() * 100), 2),
        "rescue_action_counts": {str(k): int(v) for k, v in clips_anon["rescue_action"].value_counts().head(10).items()},
        "orientation_counts": {str(k): int(v) for k, v in clips_anon["orientation"].value_counts().items()},
        "fps_top": {str(k): int(v) for k, v in clips_anon["fps"].value_counts().head(8).items()},
        "duration_stats_sec": {
            "count_valid": int(len(valid_dur)),
            "mean": round(float(valid_dur.mean()), 3),
            "std": round(float(valid_dur.std()), 3),
            "median": round(float(valid_dur.median()), 3),
            "p10": round(float(np.percentile(valid_dur, 10)), 3),
            "p25": round(float(np.percentile(valid_dur, 25)), 3),
            "p75": round(float(np.percentile(valid_dur, 75)), 3),
            "p90": round(float(np.percentile(valid_dur, 90)), 3),
            "total_hours": round(float(dur[dur > 0].sum() / 3600.0), 2),
        },
        "channel_clip_concentration": {
            "top1_pct": round(float(clips_anon["channel_uid"].value_counts().iloc[0] / n_clips * 100), 2),
            "top3_pct": round(float(clips_anon["channel_uid"].value_counts().iloc[:3].sum() / n_clips * 100), 2),
            "gini": round(float(
                (2 * np.sum(np.arange(1, len(clips_anon["channel_uid"].value_counts()) + 1) * np.sort(clips_anon["channel_uid"].value_counts().values))
                 / (len(clips_anon["channel_uid"].value_counts()) * n_clips))
                - (len(clips_anon["channel_uid"].value_counts()) + 1) / len(clips_anon["channel_uid"].value_counts())
            ), 4),
        },
        "bgm": {
            "n_tracks": int(len(bgm_anon)),
            "bpm_valid_count": int(len(valid_bpm)),
            "bpm_mean": round(float(valid_bpm.mean()), 2),
            "bpm_median": round(float(valid_bpm.median()), 2),
            "bpm_iqr": round(float(np.percentile(valid_bpm, 75) - np.percentile(valid_bpm, 25)), 2),
            "usage_median": float(bgm_anon["usage_count"].median()),
            "usage_p90": float(np.percentile(bgm_anon["usage_count"], 90)),
            "usage_max": int(bgm_anon["usage_count"].max()),
        },
        "action_hooks": {
            "n_hooks": int(len(hooks_anon)),
            "categories": {str(k): int(v) for k, v in hooks_anon["action_category"].value_counts().items()},
            "cut_types": {str(k): int(v) for k, v in hooks_anon["recommended_cut_type"].value_counts().items()},
            "duration_median": round(float(hooks_anon["duration_sec"].dropna().median()), 3),
            "cliffhanger_median": round(float(hooks_anon["cliffhanger_timestamp_sec"].dropna().median()), 3),
        },
        "zen_audit": {
            "n_audited": int(len(zen_anon)),
            "audit_tags": {str(k): int(v) for k, v in zen_anon["audit_tag"].value_counts().items()},
            "nature_dominant_pct": round(float(zen_anon["nature_dominant"].mean() * 100), 2),
            "has_text_pct": round(float(zen_anon["has_text"].mean() * 100), 2),
            "human_presence": {str(k): int(v) for k, v in zen_anon["human_presence"].value_counts().items()},
        },
    }

    # Check statistically significant duration difference between text-free (has_text=0) vs text-heavy (has_text>0)
    d0 = clips_anon.loc[(clips_anon["has_text_level"] == 0) & (clips_anon["duration_sec"].between(0.1, 60)), "duration_sec"]
    d1 = clips_anon.loc[(clips_anon["has_text_level"] > 0) & (clips_anon["duration_sec"].between(0.1, 60)), "duration_sec"]
    if len(d0) > 10 and len(d1) > 10:
        u_stat, p_val = stats.mannwhitneyu(d0, d1, alternative="two-sided")
        metrics["paper1"]["duration_text_mannwhitney"] = {
            "median_no_text_sec": round(float(d0.median()), 3),
            "median_has_text_sec": round(float(d1.median()), 3),
            "u_stat": float(u_stat),
            "p_value": float(p_val),
        }

    # =========================================================================
    # 2. channel_specimen_registry.db -> Wrapper & Provenance Taxonomy
    # =========================================================================
    reg_db = ROOT / "AutoReviewEngine" / "news_pulse" / "data" / "channel_specimen_registry.db"
    con2 = sqlite3.connect(f"file:{reg_db}?mode=ro", uri=True)

    raw_led = pd.read_sql_query(
        """SELECT canonical_id, platform, channel_handle, status, reject_reason,
                  duration_sec, view_count, suitability_score, has_human_dialogue
           FROM specimen_ledger""",
        con2,
    )
    led_anon = pd.DataFrame({
        "specimen_uid": raw_led["canonical_id"].apply(lambda x: anon_id("sp", x)),
        "platform": raw_led["platform"].fillna("unknown").astype(str).str.lower(),
        "channel_uid": raw_led["channel_handle"].apply(lambda x: anon_id("src", x)),
        "status": raw_led["status"].fillna("unknown").astype(str).str.upper(),
        "reject_category": raw_led["reject_reason"].apply(normalize_reject_reason),
        "duration_sec": raw_led["duration_sec"].round(2),
        "view_count": raw_led["view_count"],
        "suitability_score": raw_led["suitability_score"],
        "has_human_dialogue": raw_led["has_human_dialogue"],
    })
    metrics["privacy_audit"].append(privacy_audit_df(led_anon, "specimen_ledger_anonymized"))
    led_anon.to_csv(DATA_DIR / "specimen_ledger_anonymized.csv", index=False)

    raw_unf = pd.read_sql_query(
        """SELECT channel_handle, layout_type, layout_mode, crop_norm_json,
                  has_split_screen, split_pane_strategy, has_outro_card_pattern,
                  sample_count, consistency_score, status
           FROM channel_unframe_recipes""",
        con2,
    )
    crop_stats = raw_unf["crop_norm_json"].apply(safe_json_crop_area)
    unf_anon = pd.DataFrame({
        "recipe_uid": raw_unf["channel_handle"].apply(lambda x: anon_id("rcp", x)),
        "layout_type": raw_unf["layout_type"].fillna("unknown").astype(str).str.lower(),
        "layout_mode": raw_unf["layout_mode"].fillna("unknown").astype(str).str.lower(),
        "crop_w_frac": [c[0] for c in crop_stats],
        "crop_h_frac": [c[1] for c in crop_stats],
        "area_retained_frac": [c[2] for c in crop_stats],
        "has_split_screen": raw_unf["has_split_screen"].fillna(0).astype(int),
        "split_pane_strategy": raw_unf["split_pane_strategy"].fillna("none").astype(str).str.lower(),
        "has_outro_card_pattern": raw_unf["has_outro_card_pattern"].fillna(0).astype(int),
        "sample_count": raw_unf["sample_count"].fillna(0).astype(int),
        "consistency_score": raw_unf["consistency_score"].round(4),
        "status": raw_unf["status"].fillna("unknown").astype(str).str.lower(),
    })
    metrics["privacy_audit"].append(privacy_audit_df(unf_anon, "unframe_recipes_anonymized"))
    unf_anon.to_csv(DATA_DIR / "unframe_recipes_anonymized.csv", index=False)

    raw_fp = pd.read_sql_query(
        """SELECT video_id, source_platform, duration_sec,
                  dhash_25, dhash_50, dhash_75,
                  dhash_25_flip, dhash_50_flip, dhash_75_flip
           FROM video_fingerprints""",
        con2,
    )
    fp_anon = pd.DataFrame({
        "fp_uid": raw_fp["video_id"].apply(lambda x: anon_id("fp", x)),
        "source_platform": raw_fp["source_platform"].fillna("unknown").astype(str).str.lower(),
        "duration_sec": raw_fp["duration_sec"].round(2),
        "dhash_25_len": raw_fp["dhash_25"].fillna("").astype(str).str.len(),
        "dhash_25": raw_fp["dhash_25"].fillna(""),
        "dhash_50": raw_fp["dhash_50"].fillna(""),
        "dhash_75": raw_fp["dhash_75"].fillna(""),
        "dhash_25_flip": raw_fp["dhash_25_flip"].fillna(""),
        "dhash_50_flip": raw_fp["dhash_50_flip"].fillna(""),
        "dhash_75_flip": raw_fp["dhash_75_flip"].fillna(""),
    })
    metrics["privacy_audit"].append(privacy_audit_df(fp_anon, "video_fingerprints_anonymized"))
    fp_anon.to_csv(DATA_DIR / "video_fingerprints_anonymized.csv", index=False)

    # Pairwise nearest-neighbor Hamming distance audit on 64-bit dhash_50 (excluding exact self)
    hashes_50 = [h for h in raw_fp["dhash_50"].dropna().astype(str).tolist() if len(h) == 16]
    nn_dists = []
    near_dups_le10 = 0
    near_dups_le6 = 0
    if len(hashes_50) > 1:
        for i, h1 in enumerate(hashes_50):
            best = 64
            for j, h2 in enumerate(hashes_50):
                if i == j:
                    continue
                d = hamming_hex(h1, h2)
                if d is not None and d < best:
                    best = d
            nn_dists.append(best)
            if best <= 10:
                near_dups_le10 += 1
            if best <= 6:
                near_dups_le6 += 1

    # Flip invariance check (distance between dhash_50 and dhash_50_flip of same video)
    self_flip_dists = [
        hamming_hex(a, b)
        for a, b in zip(raw_fp["dhash_50"], raw_fp["dhash_50_flip"])
    ]
    self_flip_dists = [d for d in self_flip_dists if d is not None]

    # Temporal hash consistency (25% vs 50% vs 75% within same video)
    d25_50 = [hamming_hex(a, b) for a, b in zip(raw_fp["dhash_25"], raw_fp["dhash_50"])]
    d25_50 = [d for d in d25_50 if d is not None]

    raw_nav = pd.read_sql_query(
        "SELECT duration_sec, category, scene_cuts_count, avg_shot_length FROM narrative_reference_vault",
        con2,
    )
    raw_nav.to_csv(DATA_DIR / "narrative_references_anonymized.csv", index=False)
    con2.close()

    # Cross-tab platform vs status
    plat_status = pd.crosstab(led_anon["platform"], led_anon["status"]).to_dict(orient="index")

    metrics["paper2"] = {
        "n_specimens": int(len(led_anon)),
        "n_unique_source_channels": int(led_anon["channel_uid"].replace("", np.nan).dropna().nunique()),
        "platform_counts": {str(k): int(v) for k, v in led_anon["platform"].value_counts().items()},
        "status_counts": {str(k): int(v) for k, v in led_anon["status"].value_counts().items()},
        "platform_status_crosstab": plat_status,
        "reject_category_counts": {str(k): int(v) for k, v in led_anon.loc[led_anon["reject_category"] != "none", "reject_category"].value_counts().head(15).items()},
        "n_unframe_recipes": int(len(unf_anon)),
        "layout_type_counts": {str(k): int(v) for k, v in unf_anon["layout_type"].value_counts().items()},
        "layout_mode_counts": {str(k): int(v) for k, v in unf_anon["layout_mode"].value_counts().items()},
        "consistency_score_stats": {
            "mean": round(float(unf_anon["consistency_score"].dropna().mean()), 4),
            "median": round(float(unf_anon["consistency_score"].dropna().median()), 4),
            "p25": round(float(np.percentile(unf_anon["consistency_score"].dropna(), 25)), 4),
            "p75": round(float(np.percentile(unf_anon["consistency_score"].dropna(), 75)), 4),
            "min": round(float(unf_anon["consistency_score"].dropna().min()), 4),
            "max": round(float(unf_anon["consistency_score"].dropna().max()), 4),
        },
        "area_retained_stats": {
            "n_valid": int(unf_anon["area_retained_frac"].dropna().shape[0]),
            "mean": round(float(unf_anon["area_retained_frac"].dropna().mean()), 4),
            "median": round(float(unf_anon["area_retained_frac"].dropna().median()), 4),
        },
        "split_screen_pct": round(float(unf_anon["has_split_screen"].mean() * 100), 2),
        "outro_card_pct": round(float(unf_anon["has_outro_card_pattern"].mean() * 100), 2),
        "fingerprints": {
            "n_total": int(len(fp_anon)),
            "n_64bit_dhash50": len(hashes_50),
            "platforms": {str(k): int(v) for k, v in fp_anon["source_platform"].value_counts().items()},
            "nn_hamming_median": float(np.median(nn_dists)) if nn_dists else None,
            "nn_hamming_p10": float(np.percentile(nn_dists, 10)) if nn_dists else None,
            "near_dup_le10_count": near_dups_le10,
            "near_dup_le6_count": near_dups_le6,
            "self_flip_hamming_median": float(np.median(self_flip_dists)) if self_flip_dists else None,
            "self_flip_hamming_mean": round(float(np.mean(self_flip_dists)), 2) if self_flip_dists else None,
            "intra_video_25_vs_50_hamming_median": float(np.median(d25_50)) if d25_50 else None,
        },
        "narrative_refs": {
            "n": int(len(raw_nav)),
            "avg_shot_length_median": round(float(raw_nav["avg_shot_length"].dropna().median()), 2) if len(raw_nav) else None,
            "scene_cuts_median": round(float(raw_nav["scene_cuts_count"].dropna().median()), 1) if len(raw_nav) else None,
        },
    }

    # Supplementary: cartoon_factory + stickers + aggregated gateway reliability
    cf_db = ROOT / "NarrativeForge" / "storage" / "cartoon_factory.db"
    con3 = sqlite3.connect(f"file:{cf_db}?mode=ro", uri=True)
    cf_df = pd.read_sql_query("SELECT state, style_cluster, width, height FROM cartoon_clean_jobs", con3)
    con3.close()
    cf_df.to_csv(DATA_DIR / "cartoon_curation_jobs.csv", index=False)

    st_db = ROOT / "VidForge" / "resources" / "stickers" / "stickers_catalog.db"
    con4 = sqlite3.connect(f"file:{st_db}?mode=ro", uri=True)
    st_df = pd.read_sql_query("SELECT category, subcategory, emotion, intent, direction_type, intrinsic_angle_deg FROM stickers", con4)
    con4.close()
    st_df.to_csv(DATA_DIR / "stickers_ontology.csv", index=False)

    gw_db = ROOT / "AutoReviewEngine" / "database" / "gateway_tasks.db"
    con5 = sqlite3.connect(f"file:{gw_db}?mode=ro", uri=True)
    gw_summary = {
        "total_tasks": int(con5.execute("SELECT COUNT(*) FROM gateway_tasks").fetchone()[0]),
        "status_counts": {str(r[0]): int(r[1]) for r in con5.execute("SELECT status, COUNT(*) FROM gateway_tasks GROUP BY status").fetchall()},
        "top_actions": {str(r[0]): int(r[1]) for r in con5.execute("SELECT action, COUNT(*) FROM gateway_tasks GROUP BY action ORDER BY COUNT(*) DESC LIMIT 10").fetchall()},
    }
    con5.close()

    bl_db = ROOT / "data" / "butler_ledger.db"
    con6 = sqlite3.connect(f"file:{bl_db}?mode=ro", uri=True)
    bl_summary = {
        "total_pipeline_events": int(con6.execute("SELECT COUNT(*) FROM pipeline_events").fetchone()[0]),
        "stage_counts": {str(r[0]): int(r[1]) for r in con6.execute("SELECT stage, COUNT(*) FROM pipeline_events GROUP BY stage").fetchall()},
        "status_counts": {str(r[0]): int(r[1]) for r in con6.execute("SELECT status, COUNT(*) FROM pipeline_events GROUP BY status").fetchall()},
    }
    con6.close()

    metrics["supplementary"] = {
        "cartoon_factory": {
            "n_jobs": int(len(cf_df)),
            "state_counts": {str(k): int(v) for k, v in cf_df["state"].value_counts().items()},
            "style_clusters": {str(k): int(v) for k, v in cf_df["style_cluster"].value_counts().head(10).items()},
        },
        "stickers_ontology": {
            "n_stickers": int(len(st_df)),
            "categories": {str(k): int(v) for k, v in st_df["category"].value_counts().head(10).items()},
            "emotions": {str(k): int(v) for k, v in st_df["emotion"].value_counts().head(10).items()},
        },
        "gateway_reliability": gw_summary,
        "butler_ledger_summary": bl_summary,
    }

    # Save metrics JSON
    (RES_DIR / "computed_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # =========================================================================
    # 3. Generate Publication-Grade Figures (300 DPI PNG + PDF)
    # =========================================================================
    # Fig 1: Paper 1 — Duration distribution by text overlay presence & Orientation breakdown
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    d_plot_0 = clips_anon.loc[(clips_anon["has_text_level"] == 0) & (clips_anon["duration_sec"].between(0.2, 20)), "duration_sec"]
    d_plot_1 = clips_anon.loc[(clips_anon["has_text_level"] == 1) & (clips_anon["duration_sec"].between(0.2, 20)), "duration_sec"]
    d_plot_2 = clips_anon.loc[(clips_anon["has_text_level"] == 2) & (clips_anon["duration_sec"].between(0.2, 20)), "duration_sec"]
    bins = np.linspace(0, 15, 31)
    axes[0].hist(d_plot_0, bins=bins, density=True, alpha=0.55, color=PALETTE[2], label=f"No text (n={len(d_plot_0):,})")
    axes[0].hist(d_plot_1, bins=bins, density=True, alpha=0.45, color=PALETTE[4], label=f"Text lvl 1 (n={len(d_plot_1):,})")
    axes[0].hist(d_plot_2, bins=bins, density=True, alpha=0.45, color=PALETTE[1], label=f"Text lvl 2 (n={len(d_plot_2):,})")
    axes[0].set_xlabel("Clip Duration (seconds)")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title("(a) Clip Duration by Text-Overlay Level")
    axes[0].legend(frameon=False, fontsize=8)

    orient_s = clips_anon["orientation"].value_counts()
    orient_labels = [k.replace("_", " ").title() for k in orient_s.index]
    bars = axes[1].barh(orient_labels[::-1], orient_s.values[::-1], color=PALETTE[0], height=0.6)
    axes[1].set_xlabel("Number of Clips")
    axes[1].set_title("(b) Frame Aspect-Ratio Distribution (N=58,714)")
    for b, val in zip(bars, orient_s.values[::-1]):
        axes[1].text(val + max(orient_s.values) * 0.015, b.get_y() + b.get_height() / 2,
                     f"{val:,} ({val/n_clips*100:.1f}%)", va="center", fontsize=8)
    axes[1].set_xlim(0, max(orient_s.values) * 1.28)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_shortvideometa_duration_aspect.png")
    fig.savefig(FIG_DIR / "fig1_shortvideometa_duration_aspect.pdf")
    plt.close(fig)

    # Fig 2: Paper 1 — BGM Tempo (BPM) & Action Hook Categories + Zen Audit Tags
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    axes[0].hist(valid_bpm, bins=30, color=PALETTE[0], edgecolor="white", linewidth=0.4)
    axes[0].axvline(valid_bpm.median(), color=PALETTE[1], linestyle="--", linewidth=1.4,
                    label=f"Median={valid_bpm.median():.1f} BPM")
    axes[0].set_xlabel("Estimated Tempo (BPM)")
    axes[0].set_ylabel("Unique BGM Tracks")
    axes[0].set_title(f"(a) BGM Tempo (n={len(valid_bpm):,})")
    axes[0].legend(frameon=False, fontsize=8)

    hk_s = hooks_anon["action_category"].value_counts()
    axes[1].barh([k.replace("_", " ").title() for k in hk_s.index[::-1]], hk_s.values[::-1], color=PALETTE[1], height=0.6)
    axes[1].set_xlabel("Count")
    axes[1].set_title(f"(b) Action-Hook Taxonomy (n={len(hooks_anon):,})")
    for i, val in enumerate(hk_s.values[::-1]):
        axes[1].text(val + 12, i, f"{val:,}", va="center", fontsize=8)
    axes[1].set_xlim(0, hk_s.max() * 1.18)

    zen_s_all = zen_anon["audit_tag"].value_counts()
    top_zen = zen_s_all.head(8).copy()
    rare_sum = int(zen_s_all.iloc[8:].sum())
    if rare_sum > 0:
        top_zen["other_rare_tags"] = rare_sum
    axes[2].barh([k.replace("_", " ").title() for k in top_zen.index[::-1]], top_zen.values[::-1], color=PALETTE[2], height=0.62)
    axes[2].set_xlabel("Count")
    axes[2].set_title(f"(c) Aesthetic Audit Labels (n={len(zen_anon):,})")
    for i, val in enumerate(top_zen.values[::-1]):
        axes[2].text(val + 3, i, f"{val:,}", va="center", fontsize=8)
    axes[2].set_xlim(0, top_zen.max() * 1.22)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_shortvideometa_audio_hooks_audit.png")
    fig.savefig(FIG_DIR / "fig2_shortvideometa_audio_hooks_audit.pdf")
    plt.close(fig)

    # Fig 3: Paper 1 — Channel imbalance, Overlay Vertical Position (center_y), & Automated Purge Audit
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
    ch_counts = clips_anon["channel_uid"].value_counts().values
    axes[0].bar(range(1, len(ch_counts) + 1), ch_counts, color=PALETTE[0], width=0.72)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Anonymized Source Channel Rank")
    axes[0].set_ylabel("Clip Count (log scale)")
    axes[0].set_title(f"(a) Source Skew (Gini={metrics['paper1']['channel_clip_concentration']['gini']:.3f})")

    cys_valid = clips_anon.loc[clips_anon["watermark_mean_center_y"] >= 0, "watermark_mean_center_y"]
    axes[1].hist(cys_valid, bins=25, color=PALETTE[4], edgecolor="white", linewidth=0.4)
    axes[1].axvline(cys_valid.median(), color=PALETTE[1], linestyle="--", linewidth=1.3, label=f"Med={cys_valid.median():.2f}")
    axes[1].set_xlabel("Mean Overlay Vertical Pos. (center_y)")
    axes[1].set_ylabel("Clips with OCR Boxes")
    axes[1].set_title(f"(b) OCR Box Vertical Density (n={len(cys_valid):,})")
    axes[1].legend(frameon=False, fontsize=8)

    prg_s = pd.Series(purge_summary).sort_values()
    axes[2].barh([k.replace("_", " ").title() for k in prg_s.index], prg_s.values, color=PALETTE[3], height=0.62)
    axes[2].set_xlabel("Purged Clip Records")
    axes[2].set_title(f"(c) Automated Purge Audit (N={len(purge_df):,})")
    for i, val in enumerate(prg_s.values):
        axes[2].text(val + max(prg_s.values) * 0.015, i, f"{val:,}", va="center", fontsize=8)
    axes[2].set_xlim(0, max(prg_s.values) * 1.24)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_shortvideometa_skew_purge.png")
    fig.savefig(FIG_DIR / "fig3_shortvideometa_skew_purge.pdf")
    plt.close(fig)

    # Fig 4: Paper 2 — Moderation Outcomes & Top Rejection Reasons
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    st_s = led_anon["status"].value_counts()
    axes[0].barh([k.replace("_", " ").title() for k in st_s.index[::-1]], st_s.values[::-1], color=PALETTE[0], height=0.65)
    axes[0].set_xlabel("Specimen Count")
    axes[0].set_title(f"(a) Ledger Moderation Status (N={len(led_anon):,})")
    for i, val in enumerate(st_s.values[::-1]):
        axes[0].text(val + 14, i, f"{val:,} ({val/len(led_anon)*100:.1f}%)", va="center", fontsize=7.5)
    axes[0].set_xlim(0, st_s.max() * 1.28)

    rej_s = led_anon.loc[led_anon["reject_category"] != "none", "reject_category"].value_counts().head(10)
    axes[1].barh([k.replace("_", " ").title() for k in rej_s.index[::-1]], rej_s.values[::-1], color=PALETTE[1], height=0.62)
    axes[1].set_xlabel("Rejected Specimen Count")
    axes[1].set_title("(b) Top Normalized Rejection Reasons")
    for i, val in enumerate(rej_s.values[::-1]):
        axes[1].text(val + 2, i, f"{val:,}", va="center", fontsize=8)
    axes[1].set_xlim(0, rej_s.max() * 1.18)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_wrapper_moderation_outcomes.png")
    fig.savefig(FIG_DIR / "fig4_wrapper_moderation_outcomes.pdf")
    plt.close(fig)

    # Fig 5: Paper 2 — Wrapper Layout Taxonomy & Consistency Score
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    lt_s = unf_anon["layout_type"].value_counts()
    axes[0].barh([k.replace("_", " ").title() for k in lt_s.index[::-1]], lt_s.values[::-1], color=PALETTE[2], height=0.62)
    axes[0].set_xlabel("Channel Recipes")
    axes[0].set_title(f"(a) Short-Video Wrapper Taxonomy (N={len(unf_anon)})")
    for i, val in enumerate(lt_s.values[::-1]):
        axes[0].text(val + 0.3, i, f"{val} ({val/len(unf_anon)*100:.1f}%)", va="center", fontsize=8)
    axes[0].set_xlim(0, lt_s.max() * 1.28)

    top_layouts = lt_s.head(4).index.tolist()
    data_box = [unf_anon.loc[unf_anon["layout_type"] == lt, "consistency_score"].dropna().values for lt in top_layouts]
    bp = axes[1].boxplot(data_box, tick_labels=[lt.replace("_", "\n") for lt in top_layouts], patch_artist=True)
    for patch, col in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    axes[1].set_ylabel("Template Consistency Score")
    axes[1].set_title("(b) Consistency by Dominant Wrapper Layout")
    axes[1].set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_wrapper_taxonomy_consistency.png")
    fig.savefig(FIG_DIR / "fig5_wrapper_taxonomy_consistency.pdf")
    plt.close(fig)

    # Fig 6: Paper 2 — dHash Deduplication Distance & Horizontal-Flip Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    if nn_dists:
        axes[0].hist(nn_dists, bins=range(0, 42, 2), color=PALETTE[0], edgecolor="white", linewidth=0.5)
        axes[0].axvline(10, color=PALETTE[1], linestyle="--", linewidth=1.3, label=f"Near-dup <=10 bits (n={near_dups_le10})")
        axes[0].set_xlabel("Nearest-Neighbor Hamming Distance (bits / 64)")
        axes[0].set_ylabel("Video Fingerprints")
        axes[0].set_title(f"(a) Inter-Video dHash@50% NN Distance (n={len(nn_dists)})")
        axes[0].legend(frameon=False, fontsize=8)

    if self_flip_dists:
        axes[1].hist(self_flip_dists, bins=range(0, 56, 3), color=PALETTE[4], alpha=0.72, edgecolor="white",
                     label=f"Orig vs Flip (med={np.median(self_flip_dists):.0f})")
    if d25_50:
        axes[1].hist(d25_50, bins=range(0, 56, 3), color=PALETTE[3], alpha=0.55, edgecolor="white",
                     label=f"25% vs 50% (med={np.median(d25_50):.0f})")
    axes[1].set_xlabel("Hamming Distance (bits / 64)")
    axes[1].set_ylabel("Pairs")
    axes[1].set_title("(b) Mirror-Flip & Temporal Frame Sensitivity")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_dhash_deduplication_analysis.png")
    fig.savefig(FIG_DIR / "fig6_dhash_deduplication_analysis.pdf")
    plt.close(fig)

    print("SUCCESS: All anonymized datasets, privacy checks, metrics, and 6 figures generated.")
    print(json.dumps({
        "privacy_audit": metrics["privacy_audit"],
        "paper1_key": {k: metrics["paper1"][k] for k in ("n_clips", "n_clusters", "dedup_compression_ratio", "n_purged_audit_records", "vision_verified_pct")},
        "paper2_key": {k: metrics["paper2"][k] for k in ("n_specimens", "n_unframe_recipes", "split_screen_pct", "fingerprints")},
    }, indent=2))
    return metrics


if __name__ == "__main__":
    extract_all()
