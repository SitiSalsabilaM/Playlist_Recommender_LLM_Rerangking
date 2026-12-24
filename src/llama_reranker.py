"""
GPT-OSS (via OpenAI-Compatible API) Metadata-Aware Reranker and Direct Generation Scenarios.
Works with Groq, OpenRouter, OpenAI, Together, or any OpenAI-compatible endpoint.
Supports:
  1) Title + Metadata + Retrieval (Main Proposal: Reranking FT-C Top-50 candidates)
  2) Title-only (Direct LLM generation)
  3) Title + Metadata (Direct LLM generation with user context)
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from openai import OpenAI
from pydantic import BaseModel, Field


class RankedSong(BaseModel):
    rank: int
    uri: str
    song: str
    artist: str


class RankedSongsList(BaseModel):
    songs: List[RankedSong] = Field(default_factory=list)


def _extract_json_block(raw_text: str) -> str:
    """Extract JSON object/array from raw LLM response even if wrapped in markdown fences."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    start_obj = text.find("{")
    start_arr = text.find("[")
    if start_arr != -1 and (start_obj == -1 or start_arr < start_obj):
        end_arr = text.rfind("]")
        if end_arr != -1:
            arr_str = text[start_arr : end_arr + 1]
            return f'{{"songs": {arr_str}}}'
    elif start_obj != -1:
        end_obj = text.rfind("}")
        if end_obj != -1:
            return text[start_obj : end_obj + 1]
    return text


def _format_candidates(candidates_df: pd.DataFrame) -> str:
    lines = []
    for row in candidates_df.itertuples(index=False):
        idx = getattr(row, "idx", "")
        album = getattr(row, "album", "") or "-"
        dur = getattr(row, "duration_ms", 0)
        occ = getattr(row, "occurrences", 1)
        src = getattr(row, "source_playlists", "") or "-"
        lines.append(
            f"[{idx}] {row.uri} | {row.song} | {row.artist} | {album} | {dur}ms | freq={occ} | from: {src}"
        )
    return "\n".join(lines)


class LlamaPlaylistReranker:
    """Runs GPT-OSS via OpenAI-compatible API for metadata-aware playlist reranking."""

    def __init__(
        self,
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.2,
        max_retries: int = 2,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        prompts_dir: Optional[str] = None,
        llm_client: Optional[object] = None,
    ) -> None:
        self.model_name = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._custom_client = llm_client

        if self._custom_client is None:
            resolved_key = (
                api_key
                or os.getenv("LLM_API_KEY")
                or os.getenv("GROQ_API_KEY")
                or os.getenv("OPENROUTER_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
            if not resolved_key:
                raise ValueError(
                    "API key tidak ditemukan. Isi `reranker.api_key` di config.yaml "
                    "atau set environment variable LLM_API_KEY / GROQ_API_KEY / OPENAI_API_KEY."
                )
            self.client = OpenAI(
                api_key=resolved_key,
                base_url=base_url or "https://api.groq.com/openai/v1",
            )
        else:
            self.client = None

        base_prompts = Path(prompts_dir) if prompts_dir else Path(__file__).resolve().parents[1] / "prompts"
        self.rerank_prompt_tpl = (base_prompts / "rerank_metadata.txt").read_text(encoding="utf-8")
        self.title_only_tpl = (base_prompts / "generate_title_only.txt").read_text(encoding="utf-8")
        self.title_meta_tpl = (base_prompts / "generate_title_metadata.txt").read_text(encoding="utf-8")

    def _call_llm(self, rendered_prompt: str) -> str:
        if self._custom_client is not None:
            raw = self._custom_client.invoke(rendered_prompt)
            return raw if isinstance(raw, str) else getattr(raw, "content", str(raw))

        last_exc = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": rendered_prompt}],
                    temperature=self.temperature,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "429" in msg or "rate_limit" in msg:
                    m = re.search(r"try again in\s+([0-9.]+)\s*(ms|s)", msg)
                    wait_s = 12.0
                    if m:
                        val = float(m.group(1))
                        wait_s = (val / 1000.0 if m.group(2) == "ms" else val) + 1.5
                    wait_s = max(wait_s, 5.0)
                    print(f"Rate limit (429), waiting {wait_s:.1f}s before retry...")
                    time.sleep(wait_s)
                    continue
                raise
        raise last_exc

    def _invoke_and_parse(self, rendered_prompt: str, parser: PydanticOutputParser) -> Tuple[RankedSongsList, bool]:
        """Invoke LLM with retries; returns (RankedSongsList, json_valid_flag)."""
        last_err = None
        for _ in range(self.max_retries + 1):
            raw_str = self._call_llm(rendered_prompt)
            cleaned = _extract_json_block(raw_str)
            try:
                parsed = parser.parse(cleaned)
                return parsed, True
            except Exception:
                try:
                    data = json.loads(cleaned)
                    if isinstance(data, list):
                        data = {"songs": data}
                    parsed = RankedSongsList.model_validate(data)
                    return parsed, True
                except Exception as exc:
                    last_err = exc
        raise ValueError(f"Failed to parse LLM JSON output after {self.max_retries + 1} attempts: {last_err}")

    def rerank(
        self,
        title: str,
        candidates_df: pd.DataFrame,
        user_context: str = "None provided",
        top_n: int = 10,
    ) -> Tuple[pd.DataFrame, dict]:
        """
        Scenario 3 (Main Proposal): Title + Metadata + Retrieval.
        Reranks FT-C candidate songs using GPT-OSS API and validates against candidate pool.
        """
        if candidates_df.empty:
            return candidates_df.copy(), {
                "json_valid": True,
                "total_returned": 0,
                "valid_in_candidates": 0,
                "validity_rate": 1.0,
            }

        parser = PydanticOutputParser(pydantic_object=RankedSongsList)
        prompt = PromptTemplate(
            template=self.rerank_prompt_tpl,
            input_variables=["title", "user_context", "candidates", "top_n"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )
        rendered = prompt.format(
            title=title,
            user_context=user_context or "None provided",
            candidates=_format_candidates(candidates_df),
            top_n=top_n,
        )

        parsed, json_valid = self._invoke_and_parse(rendered, parser)

        uri_map: Dict[str, dict] = {}
        name_artist_map: Dict[Tuple[str, str], dict] = {}
        for row in candidates_df.to_dict(orient="records"):
            uri_map[str(row["uri"]).strip()] = row
            name_artist_map[(row["song"].strip().lower(), row["artist"].strip().lower())] = row

        valid_records: List[dict] = []
        seen_keys = set()
        total_returned = len(parsed.songs)
        valid_count = 0

        for item in parsed.songs:
            matched = uri_map.get(item.uri.strip())
            if matched is None:
                matched = name_artist_map.get((item.song.strip().lower(), item.artist.strip().lower()))
            if matched is None:
                continue

            valid_count += 1
            dedup_key = (matched["song"].strip().lower(), matched["artist"].strip().lower())
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            valid_records.append(
                {
                    "rank": len(valid_records) + 1,
                    "uri": matched["uri"],
                    "song": matched["song"],
                    "artist": matched["artist"],
                    "album": matched.get("album", ""),
                    "duration_ms": matched.get("duration_ms", 0),
                    "occurrences": matched.get("occurrences", 1),
                    "voting_rank": matched.get("voting_rank", 0),
                }
            )
            if len(valid_records) >= top_n:
                break

        validity_rate = (valid_count / total_returned) if total_returned > 0 else 0.0
        validity_info = {
            "json_valid": json_valid,
            "total_returned": total_returned,
            "valid_in_candidates": valid_count,
            "validity_rate": validity_rate,
        }
        return pd.DataFrame(valid_records), validity_info

    def generate_direct(
        self,
        title: str,
        user_context: Optional[str] = None,
        top_n: int = 10,
    ) -> Tuple[pd.DataFrame, dict]:
        """Scenario 1 (Title-only) & Scenario 2 (Title + Metadata) without Retrieval."""
        parser = PydanticOutputParser(pydantic_object=RankedSongsList)
        if user_context:
            prompt = PromptTemplate(
                template=self.title_meta_tpl,
                input_variables=["title", "user_context", "top_n"],
                partial_variables={"format_instructions": parser.get_format_instructions()},
            )
            rendered = prompt.format(title=title, user_context=user_context, top_n=top_n)
        else:
            prompt = PromptTemplate(
                template=self.title_only_tpl,
                input_variables=["title", "top_n"],
                partial_variables={"format_instructions": parser.get_format_instructions()},
            )
            rendered = prompt.format(title=title, top_n=top_n)

        parsed, json_valid = self._invoke_and_parse(rendered, parser)
        records = []
        seen = set()
        for item in parsed.songs:
            key = (item.song.strip().lower(), item.artist.strip().lower())
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "rank": len(records) + 1,
                    "uri": item.uri.strip() or "unknown",
                    "song": item.song.strip(),
                    "artist": item.artist.strip(),
                }
            )
            if len(records) >= top_n:
                break

        return pd.DataFrame(records), {"json_valid": json_valid, "total_returned": len(parsed.songs)}
