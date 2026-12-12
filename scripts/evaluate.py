"""
Evaluate and compare FT-C + Voting vs FT-C + Llama Reranking (and optional direct LLM scenarios)
against ground truth test set (subset_22.yml).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_recommendation_metrics


def resolve_path(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (ROOT / path).resolve())


def load_ground_truth(yaml_path: str) -> dict:
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    gt = {}
    for pl in data["playlists"]:
        pid = str(pl["pid"]).strip()
        tracks = [(t["uri"], t["song"], t["artist"]) for t in pl["tracks"]]
        gt[pid] = {"title": pl["playlist_title"], "tracks": tracks}
    return gt


def load_ranked_csv(csv_path: Path):
    tracks = []
    occurrences = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tracks.append((row.get("uri", ""), row.get("song", ""), row.get("artist", "")))
            if "occurrences" in row and row["occurrences"] != "":
                occurrences.append(int(float(row["occurrences"])))
    return tracks, occurrences


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Voting vs Llama Reranking")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gt = load_ground_truth(resolve_path(cfg["paths"]["ground_truth_yaml"]))

    out_root = Path(args.output_dir)
    runs_dir = out_root / "batch_runs"
    if not runs_dir.exists():
        raise FileNotFoundError(f"No batch_runs found at {runs_dir}. Run run_batch_experiment.py first.")

    validity_path = out_root / "validity_summary.json"
    validity_logs = json.loads(validity_path.read_text(encoding="utf-8")) if validity_path.exists() else {}

    summary_rows = []
    detailed_report = {}

    for method_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        method_name = method_dir.name
        per_playlist = {}
        agg = {}

        for csv_file in sorted(method_dir.glob("ranked_*.csv")):
            pid = csv_file.stem.replace("ranked_", "")
            if pid not in gt:
                continue
            rec_tracks, occs = load_ranked_csv(csv_file)
            metrics = compute_recommendation_metrics(
                recommended_tracks=rec_tracks,
                relevant_tracks=gt[pid]["tracks"],
                top_n=args.top_n,
                occurrences_list=occs if occs else None,
            )
            per_playlist[pid] = {"title": gt[pid]["title"], "metrics": metrics}
            for k, v in metrics.items():
                agg.setdefault(k, []).append(v)

        if not per_playlist:
            continue

        mean_metrics = {k: sum(vals) / len(vals) for k, vals in agg.items()}
        mean_metrics["playlists_evaluated"] = len(per_playlist)

        if method_name == "ftc_llama_rerank" and validity_logs:
            rates = [v.get("validity_rate", 0.0) for v in validity_logs.values()]
            json_ok = [1.0 if v.get("json_valid", False) else 0.0 for v in validity_logs.values()]
            mean_metrics["OutputValidityRate"] = sum(rates) / len(rates) if rates else 0.0
            mean_metrics["JSONValidRate"] = sum(json_ok) / len(json_ok) if json_ok else 0.0

        detailed_report[method_name] = {"aggregate": mean_metrics, "per_playlist": per_playlist}
        row = {"method": method_name, **mean_metrics}
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    eval_csv = out_root / "evaluation_comparison.csv"
    eval_json = out_root / "evaluation_report.json"
    summary_df.to_csv(eval_csv, index=False)
    eval_json.write_text(json.dumps(detailed_report, indent=2), encoding="utf-8")

    print("\n=== EVALUATION COMPARISON ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved comparison CSV to: {eval_csv}")
    print(f"Saved full JSON report to: {eval_json}")


if __name__ == "__main__":
    main()
