"""
Interactive Online / Demo Mode (After Evaluation).
User inputs a playlist title + optional mood/context, and receives side-by-side
recommendations from FT-C + Voting (Baseline) vs FT-C + Llama Reranking.
"""

import argparse
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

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
    parser = argparse.ArgumentParser(description="Interactive Playlist Recommender (Voting vs Llama Reranking)")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    paths = cfg["paths"]
    ret_cfg = cfg["retrieval"]
    llm_cfg = cfg["reranker"]

    print("Loading FT-C model & precomputed playlist embeddings...")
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

    try:
        while True:
            title = input("\nMasukkan judul playlist (atau 'exit' untuk keluar): ").strip()
            if not title or title.lower() in {"exit", "quit"}:
                break
            context = input("Konteks/suasana tambahan (opsional, tekan Enter jika kosong): ").strip()

            similar_playlists = retriever.retrieve_similar_playlists(
                playlist_title=title,
                top_k=ret_cfg["top_k_playlists"],
            )
            voting_df, candidates_df = build_candidates_and_voting(
                similar_playlists=similar_playlists,
                data_store=data_store,
                top_n_voting=llm_cfg["top_n_recommendations"],
                max_candidates_for_llm=ret_cfg["max_candidates_for_llm"],
            )

            print("\n--- [Baseline] FT-C + Frequency Voting ---")
            for r in voting_df.itertuples(index=False):
                print(f"{r.rank:2d}. {r.song} — {r.artist} (freq={r.occurrences})")

            print(f"\n--- [Pengembangan] FT-C + LLM ({llm_cfg['model']}) Reranking ---")
            reranked_df, val_info = reranker.rerank(
                title=title,
                candidates_df=candidates_df,
                user_context=context or "None provided",
                top_n=llm_cfg["top_n_recommendations"],
            )
            for r in reranked_df.itertuples(index=False):
                print(f"{r.rank:2d}. {r.song} — {r.artist} (freq={r.occurrences})")
            print(f"[Validity: {val_info['valid_in_candidates']}/{val_info['total_returned']} valid candidates]")
    finally:
        data_store.close()


if __name__ == "__main__":
    main()
