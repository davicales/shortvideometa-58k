"""Automated integrity, privacy, and flip-invariant dHash audit for ShortVideoMeta-58K."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "ci_verification_report.json"

LEAK_RE = re.compile(
    r"(https?://(?!(?:doi\.org|orcid\.org|github\.com|raw\.githubusercontent\.com|huggingface\.co|zenodo\.org|img\.shields\.io)\b)|[A-Za-z]:\\Users\\|CLOAK_DISPATCH|UPLOAD_CLOAK|AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z]{20,})",
    re.I,
)


def hamming_hex(a: str, b: str) -> int:
    return (int(a.strip().lower(), 16) ^ int(b.strip().lower(), 16)).bit_count()


def audit_fingerprints(threshold: int = 10) -> dict:
    fp_path = DATA_DIR / "video_fingerprints_anonymized.csv"
    rows = list(csv.DictReader(fp_path.open(encoding="utf-8")))
    n = len(rows)
    valid = [
        r for r in rows
        if len(r.get("dhash_50", "").strip()) == 16 and len(r.get("dhash_50_flip", "").strip()) == 16
    ]
    direct_pairs = 0
    flip_only_pairs = 0
    same_platform_flip = 0
    cross_platform_flip = 0
    for i in range(len(valid)):
        ai = valid[i]["dhash_50"]
        af = valid[i]["dhash_50_flip"]
        pi = valid[i]["source_platform"]
        for j in range(i + 1, len(valid)):
            bj = valid[j]["dhash_50"]
            pj = valid[j]["source_platform"]
            d_dir = hamming_hex(ai, bj)
            d_flp = hamming_hex(af, bj)
            if d_dir <= threshold:
                direct_pairs += 1
            elif d_flp <= threshold:
                flip_only_pairs += 1
                if pi == pj:
                    same_platform_flip += 1
                else:
                    cross_platform_flip += 1
    return {
        "total_rows": n,
        "valid_dhash50_rows": len(valid),
        "threshold_bits": threshold,
        "direct_near_dup_pairs": direct_pairs,
        "mirror_flip_only_near_dup_pairs": flip_only_pairs,
        "mirror_flip_same_platform": same_platform_flip,
        "mirror_flip_cross_platform": cross_platform_flip,
    }


def check_preflight_v1_2() -> dict:
    p = DATA_DIR / "preflight_pipeline_events_agg_v1_2.csv"
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    bad = [r for r in rows if "CLOAK" in r["stage"].upper()]
    preflight_sum = sum(int(r["count"]) for r in rows if r["stage"] == "PREFLIGHT")
    if bad:
        raise AssertionError(f"Sensitive stage leaked in v1.2 CSV: {bad}")
    if preflight_sum != 518:
        raise AssertionError(f"Expected PREFLIGHT total 518, got {preflight_sum}")
    return {"rows": len(rows), "preflight_total": preflight_sum, "sensitive_stages": 0}


def check_leakage_audit_json() -> dict:
    p = RESULTS_DIR / "leakage_audit_2027.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["group_structure"]["n_clips"] == 58714
    assert data["group_structure"]["n_source_videos"] == 16841
    assert data["paper1_duration_cluster_bootstrap"]["channel_cluster_boot_1000"]["diff_sec_ci95"][0] < 0
    return {
        "n_clips": data["group_structure"]["n_clips"],
        "n_source_videos": data["group_structure"]["n_source_videos"],
        "naive_sv_overlap": data["group_structure"]["naive_skf_leakage_fraction"]["test_clips_sharing_source_video_in_train_mean"],
        "dt3_ocr_only_f1": data["circularity_audit"]["decision_tree_ocr_only_depth3_gkf_sv_macro_f1"],
        "channel_boot_ci95_sec": data["paper1_duration_cluster_bootstrap"]["channel_cluster_boot_1000"]["diff_sec_ci95"],
    }


def check_privacy_scan() -> dict:
    targets = [
        ROOT / "README.md",
        ROOT / "OUTREACH_TEMPLATES.md",
        DATA_DIR / "README.md",
        DATA_DIR / "preflight_pipeline_events_agg_v1_2.csv",
        RESULTS_DIR / "leakage_audit_2027.json",
    ]
    hits = []
    for t in targets:
        if not t.exists():
            continue
        txt = t.read_text(encoding="utf-8", errors="ignore")
        for m in LEAK_RE.finditer(txt):
            hits.append(f"{t.name}:{m.group(0)[:24]}")
    if hits:
        raise AssertionError(f"Privacy/leak hits found: {hits}")
    return {"files_scanned": len(targets), "hits": 0}


def main() -> None:
    report = {
        "fingerprint_audit_dhash50": audit_fingerprints(threshold=10),
        "preflight_v1_2": check_preflight_v1_2(),
        "leakage_audit_check": check_leakage_audit_json(),
        "privacy_scan": check_privacy_scan(),
        "human_template_rows": sum(1 for _ in csv.DictReader((DATA_DIR / "human_validation_template_200.csv").open(encoding="utf-8"))),
    }
    assert report["human_template_rows"] == 200
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
