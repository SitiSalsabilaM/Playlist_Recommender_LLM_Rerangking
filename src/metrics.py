"""
Evaluation metrics for playlist recommendation & LLM reranking:
  - Accuracy & Ranking: HIT@N, Precision@N, Recall@N, MRR@N, R-Precision, NDCG@N
  - Diversity & Popularity Bias: Artist Diversity@N, Mean Occurrences
  - LLM Reliability: Output Validity, Ranking Consistency
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

TrackTuple = Tuple[str, str]  # Normalized (song_lower, artist_lower)


def _normalize_tracks(tracks: Sequence[Tuple[str, str, str]]) -> List[TrackTuple]:
    """Normalize (uri, song, artist) tuples to lowercase (song, artist) for fair matching."""
    return [(song.strip().lower(), artist.strip().lower()) for _, song, artist in tracks]


def compute_recommendation_metrics(
    recommended_tracks: Sequence[Tuple[str, str, str]],
    relevant_tracks: Sequence[Tuple[str, str, str]],
    top_n: int = 10,
    occurrences_list: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """
    Compute all quantitative recommendation metrics for a single playlist.
    """
    rec_norm = _normalize_tracks(recommended_tracks)
    rel_norm = _normalize_tracks(relevant_tracks)

    g_t = set(rel_norm)
    g_a = {artist for _, artist in rel_norm}
    r_len = len(g_t)

    top_r = rec_norm[:r_len] if r_len > 0 else []
    s_t = set(top_r)
    s_a = {artist for _, artist in top_r}

    # R-Precision with artist bonus (weight 0.25, matching RecSys '25 paper Eq. 4)
    exact_matches = s_t & g_t
    matched_artists = s_a & g_a
    r_precision = (len(exact_matches) + 0.25 * len(matched_artists)) / r_len if r_len > 0 else 0.0

    # Top-N metrics
    rec_top_n = rec_norm[:top_n]
    hits = sum(1 for t in rec_top_n if t in g_t)
    hit_at_n = hits / min(top_n, len(g_t)) if len(g_t) > 0 else 0.0
    precision = hits / len(rec_top_n) if len(rec_top_n) > 0 else 0.0
    recall = hits / len(g_t) if len(g_t) > 0 else 0.0

    mrr = 0.0
    for idx, t in enumerate(rec_top_n):
        if t in g_t:
            mrr = 1.0 / (idx + 1)
            break

    # NDCG@N (matching reference evaluate_rankings.py)
    rel_binary = [1 if t in g_t else 0 for t in rec_top_n]

    def _dcg(rels: List[int]) -> float:
        return sum(rel_i / math.log2(i + 2) for i, rel_i in enumerate(rels))

    dcg_val = _dcg(rel_binary)
    idcg_val = _dcg(sorted(rel_binary, reverse=True))
    ndcg = dcg_val / idcg_val if idcg_val > 0 else 0.0

    # Artist Diversity@N (from Kelompok 5 Proposal)
    unique_artists = {artist for _, artist in rec_top_n}
    artist_diversity = len(unique_artists) / len(rec_top_n) if len(rec_top_n) > 0 else 0.0

    # Popularity Bias Indicator: mean occurrences in retrieved 50 playlists
    mean_occ = 0.0
    if occurrences_list:
        occ_top_n = list(occurrences_list)[:top_n]
        mean_occ = sum(occ_top_n) / len(occ_top_n) if occ_top_n else 0.0

    return {
        f"HIT@{top_n}": hit_at_n,
        f"Precision@{top_n}": precision,
        f"Recall@{top_n}": recall,
        f"MRR@{top_n}": mrr,
        "R-Precision": r_precision,
        f"NDCG@{top_n}": ndcg,
        f"ArtistDiversity@{top_n}": artist_diversity,
        "MeanOccurrences": mean_occ,
    }


def compute_ranking_consistency(
    run_a: Sequence[Tuple[str, str, str]],
    run_b: Sequence[Tuple[str, str, str]],
    top_n: int = 10,
) -> Dict[str, float]:
    """
    Measure stability between two repeated LLM runs on the same input:
      - Jaccard@N: set overlap of recommended songs
      - ExactPositionMatch@N: fraction of positions with identical song
    """
    a = _normalize_tracks(run_a)[:top_n]
    b = _normalize_tracks(run_b)[:top_n]
    set_a, set_b = set(a), set(b)
    union = set_a | set_b
    jaccard = len(set_a & set_b) / len(union) if union else 1.0

    min_len = min(len(a), len(b))
    pos_match = sum(1 for i in range(min_len) if a[i] == b[i]) / max(len(a), len(b), 1)
    return {
        f"Jaccard@{top_n}": jaccard,
        f"ExactPositionMatch@{top_n}": pos_match,
    }
