"""
FT-C Semantic Retriever, Frequency Voting Baseline, and Metadata-Aware Candidate Deduplicator.
"""

from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from .data_store import MPDDataStore


class FTCRetriever:
    """Loads fine-tuned Sentence-BERT (FT-C) and precomputed playlist embeddings."""

    def __init__(
        self,
        model_dir: str,
        embeddings_pkl: str,
        base_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        self.model = AutoModel.from_pretrained(model_dir)
        self.model.eval()
        self.model.to(self.device)

        with open(embeddings_pkl, "rb") as f:
            raw_embeddings = pickle.load(f)

        # Support both {pid: {"embedding": vec}} (reference format) and {pid: vec}
        self.pids: List[str] = []
        vecs = []
        for pid, val in raw_embeddings.items():
            vec = val["embedding"] if isinstance(val, dict) else val
            self.pids.append(str(pid).strip())
            vecs.append(np.asarray(vec, dtype=np.float32))

        mat = np.vstack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.norm_matrix = mat / norms

    def encode_title(self, playlist_title: str) -> np.ndarray:
        """Compute L2-normalized embedding for a playlist title."""
        with torch.no_grad():
            inputs = self.tokenizer(
                playlist_title,
                return_tensors="pt",
                truncation=True,
                padding=True,
            ).to(self.device)
            outputs = self.model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy().astype(np.float32)

        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb

    def retrieve_similar_playlists(
        self,
        playlist_title: str,
        top_k: int = 50,
        exclude_pid: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Return top-k (pid, cosine_similarity) pairs using vectorized dot product."""
        q = self.encode_title(playlist_title)
        scores = self.norm_matrix @ q

        # Fetch slightly more if excluding query pid
        fetch_k = min(len(self.pids), top_k + (1 if exclude_pid else 0))
        top_idx = np.argpartition(scores, -fetch_k)[-fetch_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        exclude_str = str(exclude_pid).strip() if exclude_pid is not None else None
        results: List[Tuple[str, float]] = []
        for idx in top_idx:
            pid = self.pids[idx]
            if exclude_str and pid == exclude_str:
                continue
            results.append((pid, float(scores[idx])))
            if len(results) >= top_k:
                break
        return results


def build_candidates_and_voting(
    similar_playlists: List[Tuple[str, float]],
    data_store: MPDDataStore,
    top_n_voting: int = 10,
    max_candidates_for_llm: int = 50,
    return_stats: bool = False,
):
    """
    Lookup tracks & metadata ONLY for the retrieved Top-K playlists.

    Returns:
        voting_df: Top-N songs ranked strictly by occurrence frequency (Baseline).
        candidates_df: Deduplicated candidate songs with rich metadata for LLM reranking.
    """
    pids = [pid for pid, _ in similar_playlists]
    sim_map = {pid: sim for pid, sim in similar_playlists}

    playlist_meta = data_store.get_playlist_metadata(pids)
    playlist_tracks = data_store.get_tracks_for_playlists(pids)

    # Deduplicate by normalized (track_name, artist_name) so identical songs with
    # different Spotify URIs don't waste LLM tokens, while preserving canonical URI.
    agg: Dict[Tuple[str, str], dict] = {}
    freq_counter: Counter = Counter()

    for pid in pids:
        p_info = playlist_meta.get(pid, {})
        p_title = p_info.get("name", "")
        p_descr = p_info.get("description", "")
        p_sim = sim_map.get(pid, 0.0)

        seen_in_this_playlist = set()
        for t in playlist_tracks.get(pid, []):
            song = t["track_name"].strip()
            artist = t["artist_name"].strip()
            key = (song.lower(), artist.lower())

            freq_counter[key] += 1
            if key not in agg:
                agg[key] = {
                    "uri": t["track_uri"],
                    "song": song,
                    "artist": artist,
                    "album": t.get("album_name", ""),
                    "duration_ms": t.get("duration_ms", 0),
                    "occurrences": 0,
                    "max_playlist_sim": p_sim,
                    "source_playlists": [],
                    "source_descriptions": [],
                }

            agg[key]["occurrences"] += 1
            if p_sim > agg[key]["max_playlist_sim"]:
                agg[key]["max_playlist_sim"] = p_sim

            if key not in seen_in_this_playlist:
                if p_title and len(agg[key]["source_playlists"]) < 3:
                    agg[key]["source_playlists"].append(p_title)
                if p_descr and len(agg[key]["source_descriptions"]) < 2:
                    agg[key]["source_descriptions"].append(p_descr)
                seen_in_this_playlist.add(key)

    total_raw_tracks = sum(len(playlist_tracks.get(pid, [])) for pid in pids)

    if not agg:
        empty_cols = ["rank", "uri", "song", "artist", "album", "duration_ms", "occurrences"]
        empty_pair = (pd.DataFrame(columns=empty_cols), pd.DataFrame(columns=empty_cols))
        if return_stats:
            return (*empty_pair, {"total_raw_tracks": 0, "total_unique_tracks": 0})
        return empty_pair

    all_rows = list(agg.values())

    # 1. Baseline: Voting (sorted by occurrences desc, then max_playlist_sim desc)
    all_voting_sorted = sorted(
        all_rows,
        key=lambda r: (r["occurrences"], r["max_playlist_sim"]),
        reverse=True,
    )
    for rank, r in enumerate(all_voting_sorted, start=1):
        r["voting_rank"] = rank

    voting_sorted = all_voting_sorted[:top_n_voting]

    voting_records = []
    for rank, r in enumerate(voting_sorted, start=1):
        voting_records.append(
            {
                "rank": rank,
                "uri": r["uri"],
                "song": r["song"],
                "artist": r["artist"],
                "album": r["album"],
                "duration_ms": r["duration_ms"],
                "occurrences": r["occurrences"],
                "voting_rank": r["voting_rank"],
            }
        )
    voting_df = pd.DataFrame(voting_records)

    # 2. Candidate pool for LLM Reranking (deduplicated & capped to save tokens)
    # Sort by a balanced signal (occurrences & max_playlist_sim) before capping
    # so both popular and high-similarity playlist tracks enter the candidate pool.
    candidates_sorted = sorted(
        all_rows,
        key=lambda r: (r["occurrences"] * 0.5 + r["max_playlist_sim"] * 5.0),
        reverse=True,
    )[:max_candidates_for_llm]

    cand_records = []
    for idx, r in enumerate(candidates_sorted, start=1):
        cand_records.append(
            {
                "idx": idx,
                "uri": r["uri"],
                "song": r["song"],
                "artist": r["artist"],
                "album": r["album"],
                "duration_ms": r["duration_ms"],
                "occurrences": r["occurrences"],
                "voting_rank": r["voting_rank"],
                "source_playlists": "; ".join(r["source_playlists"]),
                "source_descriptions": "; ".join(r["source_descriptions"]),
            }
        )
    candidates_df = pd.DataFrame(cand_records)

    if return_stats:
        return voting_df, candidates_df, {
            "total_raw_tracks": total_raw_tracks,
            "total_unique_tracks": len(all_rows),
        }
    return voting_df, candidates_df
