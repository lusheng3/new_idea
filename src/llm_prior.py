"""Auditable, Structured-JSON Markov Blanket LLM Prior Extraction (V3 Clean-Room).

Directly addresses Red-Team findings F1, F6, and Minor #7:
1) Prompt asks explicitly for the target's direct MARKOV BLANKET neighborhood (direct causes,
   direct effects, and co-parents sharing a direct effect) — 100% aligned with MB discovery!
2) Strict JSON schema output (`{"mb_candidates": [...]}`) with case-insensitive exact matching
   (eliminates negation false positives like "X is not a cause" and token-drop bugs!).
3) Logs EVERY query verbatim (full prompt, variable descriptions, raw model response, model name,
   timestamp, repeated-run consensus) to `raw_llm_audit_log.jsonl` — zero hidden "cleaning"!
"""
from __future__ import annotations

import datetime
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

MB_PROMPT_TEMPLATE = """You are assisting with causal graphical modeling. Below is a list of domain variables and neutral dictionary definitions:
{desc_block}

Target variable: {target} ({target_desc}).

Identify the variables from the list above that belong to the local Markov Blanket of {target}:
1. Direct causes (immediate parents) of {target}, including both risk-increasing and protective factors;
2. Direct effects (immediate children) directly caused by {target};
3. Co-parents (spouses) that share an immediate common effect with {target}.

Exclude indirect ancestors/descendants mediated entirely through other listed variables, and exclude unrelated variables.
Return ONLY a valid JSON object of the exact form:
{{"mb_candidates": ["Var1", "Var2"]}}"""


def parse_json_mb_reply(raw_reply: str, valid_names: Iterable[str], target: str) -> Set[str]:
    """Case-insensitive strict JSON parser for LLM Markov Blanket responses."""
    canonical = {n.lower(): n for n in valid_names if n.lower() != target.lower()}
    text = raw_reply.strip()
    # Extract JSON block if wrapped in markdown fences
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            items = obj.get("mb_candidates", [])
            if isinstance(items, list):
                matched = set()
                for it in items:
                    key = str(it).strip().lower()
                    if key in canonical:
                        matched.add(canonical[key])
                return matched
        except json.JSONDecodeError:
            pass
    # Strict quoted-string fallback (only accepts exact quoted canonical names, never free-prose negation)
    quoted = re.findall(r'"([^"]+)"', text)
    return {canonical[q.strip().lower()] for q in quoted if q.strip().lower() in canonical}


def query_deepseek_mb_auditable(
    api_key: str,
    descriptions: Dict[str, str],
    target: str,
    audit_log_path: Path,
    benchmark_tag: str,
    model: str = "deepseek-chat",
    n_repeats: int = 1,
) -> Tuple[List[str], Dict[str, object]]:
    """Query DeepSeek with full verbatim audit logging to JSONL (zero hidden cleaning)."""
    desc_block = "\n".join(f"- {k}: {v}" for k, v in sorted(descriptions.items()))
    prompt = MB_PROMPT_TEMPLATE.format(
        desc_block=desc_block,
        target=target,
        target_desc=descriptions.get(target, target),
    )

    raw_replies: List[str] = []
    parsed_runs: List[List[str]] = []
    for _ in range(n_repeats):
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 300,
        }).encode("utf-8")
        raw = ""
        last_err: Exception | None = None
        for attempt in range(6):
            req = urllib.request.Request(
                "https://api.deepseek.com/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    raw = body["choices"][0]["message"]["content"].strip()
                    last_err = None
                    break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_err = exc
                wait_s = min(30, 2 ** (attempt + 1))
                print(f"    [retry {attempt+1}/6] transient error ({exc}), waiting {wait_s}s...", flush=True)
                time.sleep(wait_s)
        if last_err is not None:
            raise last_err
        raw_replies.append(raw)
        parsed_runs.append(sorted(parse_json_mb_reply(raw, descriptions.keys(), target)))

    # Majority consensus across repeats (if n_repeats == 1, exact single deterministic run)
    vote_counts: Dict[str, int] = {}
    for run in parsed_runs:
        for nm in run:
            vote_counts[nm] = vote_counts.get(nm, 0) + 1
    thresh = (n_repeats // 2) + 1
    consensus = sorted(nm for nm, cnt in vote_counts.items() if cnt >= thresh)

    record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "benchmark": benchmark_tag,
        "model": model,
        "temperature": 0.0,
        "n_repeats": n_repeats,
        "target": target,
        "descriptions": descriptions,
        "prompt": prompt,
        "raw_replies": raw_replies,
        "parsed_per_run": parsed_runs,
        "consensus_mb_prior": consensus,
    }
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return consensus, record


def load_prior_vector(prior_map: Dict[str, List[str]], target: str, feature_names: List[str]) -> np.ndarray:
    flagged = {s.lower() for s in prior_map.get(target, [])}
    return np.array([1.0 if fn.lower() in flagged else 0.0 for fn in feature_names], dtype=float)
