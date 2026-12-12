"""
Batch experiment runner on Test Set (e.g., subset_22.yml).
Runs:
  1. ftc_voting               (Baseline from paper)
  2. ftc_llama_rerank         (Main Proposal: Title + Metadata + Retrieval with Llama)
  3. llama_title_only         (Optional: --include-direct-llm)
  4. llama_title_metadata     (Optional: --include-direct-llm)
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.data_store import MPDDataStore
from src.llama_reranker import LlamaPlaylistReranker
from src.retriever import FTCRetriever, build_candidates_and_voting


def resolve_path(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (ROOT / path).resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FT-C Voting vs Llama Reranking on Test Set")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--output-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--include-direct-llm", action="store_true", help="Also run Title-only & Title+Metadata")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test playlists")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    ret_cfg = cfg["retrieval"]
    llm_cfg = cfg["reranker"]

    gt_path = resolve_path(paths["ground_truth_yaml"])
    with open(gt_path, "r", encoding="utf-8") as f:
        playlists = yaml.safe_load(f)["playlists"]
    if args.limit:
        playlists = playlists[: args.limit]

    out_root = Path(args.output_dir)
    runs_dir = out_root / "batch_runs"
    cand_dir = out_root / "candidates"
    (runs_dir / "ftc_voting").mkdir(parents=True, exist_ok=True)
    (runs_dir / "ftc_llama_rerank").mkdir(parents=True, exist_ok=True)
    cand_dir.mkdir(parents=True, exist_ok=True)
    if args.include_direct_llm:
        (runs_dir / "llama_title_only").mkdir(parents=True, exist_ok=True)
        (runs_dir / "llama_title_metadata").mkdir(parents=True, exist_ok=True)

    print("Loading FT-C Retriever & Precomputed Embeddings...")
    retriever = FTCRetriever(
        model_dir=resolve_path(paths["ftc_model_dir"]),
        embeddings_pkl=resolve_path(paths["playlist_embeddings_pkl"]),
        base_model_name=paths.get("base_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
    )

    data_store = MPDDataStore(
        csv_folder=resolve_path(paths["csv_folder"]),
        sqlite_db_path=resolve_path(paths["sqlite_db_path"]),
    )

    reranker = LlamaPlaylistReranker(
        model=llm_cfg["model"],
        temperature=llm_cfg["temperature"],
        max_retries=llm_cfg.get("max_retries", 2),
        base_url=llm_cfg.get("base_url"),
        api_key=llm_cfg.get("api_key"),
    )

    validity_logs = {}
    top_n = llm_cfg["top_n_recommendations"]

    try:
        for pl in tqdm(playlists, desc="Processing Test Playlists"):
            pid = str(pl["pid"]).strip()
            title = pl["playlist_title"]
            user_context = pl.get("description", "") or f"Playlist themed '{title}'"

            # 1. FT-C Retrieval (Top-50 similar playlists, excluding query pid)
            exclude_pid = pid if ret_cfg.get("exclude_query_pid", True) else None
            similar_playlists = retriever.retrieve_similar_playlists(
                playlist_title=title,
                top_k=ret_cfg["top_k_playlists"],
                exclude_pid=exclude_pid,
            )

            # 2. Voting Baseline + Deduplicated Candidates with Metadata
            voting_df, candidates_df = build_candidates_and_voting(
                similar_playlists=similar_playlists,
                data_store=data_store,
                top_n_voting=top_n,
                max_candidates_for_llm=ret_cfg["max_candidates_for_llm"],
            )

            voting_df.to_csv(runs_dir / "ftc_voting" / f"ranked_{pid}.csv", index=False)
            candidates_df.to_csv(cand_dir / f"candidates_{pid}.csv", index=False)

            # 3. Llama Metadata-Aware Reranking
            try:
                reranked_df, val_info = reranker.rerank(
                    title=title,
                    candidates_df=candidates_df,
                    user_context=user_context,
                    top_n=top_n,
                )
                reranked_df.to_csv(runs_dir / "ftc_llama_rerank" / f"ranked_{pid}.csv", index=False)
                validity_logs[pid] = val_info
            except Exception as exc:
                print(f"\n[WARN] Rerank failed for PID {pid} ({title}): {exc}")
                validity_logs[pid] = {"json_valid": False, "error": str(exc), "validity_rate": 0.0}

            # 4. Optional Direct LLM Scenarios (Title-only & Title+Metadata)
            if args.include_direct_llm:
                try:
                    t_only_df, _ = reranker.generate_direct(title=title, user_context=None, top_n=top_n)
                    t_only_df.to_csv(runs_dir / "llama_title_only" / f"ranked_{pid}.csv", index=False)
                except Exception as exc:
                    print(f"\n[WARN] Title-only failed for PID {pid}: {exc}")

                try:
                    t_meta_df, _ = reranker.generate_direct(title=title, user_context=user_context, top_n=top_n)
                    t_meta_df.to_csv(runs_dir / "llama_title_metadata" / f"ranked_{pid}.csv", index=False)
                except Exception as exc:
                    print(f"\n[WARN] Title+Metadata failed for PID {pid}: {exc}")
    finally:
        data_store.close()

    with open(out_root / "validity_summary.json", "w", encoding="utf-8") as f:
        json.dump(validity_logs, f, indent=2)

    print(f"\nBatch experiment completed. Outputs saved to: {out_root}")


if __name__ == "__main__":
    main()
