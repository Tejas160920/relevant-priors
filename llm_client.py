"""LLM-based relevance classifier.

Design choices that matter for the challenge constraints:
  * One OpenAI call per case, with all priors in a single batched prompt.
    The brief explicitly warns that one call per prior will time out on the
    private split.
  * Strict JSON output via response_format={"type": "json_object"}.
  * On-disk cache keyed by (current_desc, prior_desc). Descriptions repeat
    heavily across patients, so the cache absorbs most retries and
    intra-batch duplication.
  * Per-prior fallback: if the model omits a study_id we'd otherwise skip
    (skipped == wrong), so the calling code falls back to heuristic for
    missing entries.
"""
from __future__ import annotations
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Dict, Optional

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError, BadRequestError

from schemas import Case


_DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
_CACHE_PATH = Path(os.getenv("LLM_CACHE_PATH", ".cache/llm_cache.json"))
_CACHE_LOCK = threading.Lock()
_CLIENT: Optional[OpenAI] = None


def _client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI()  # reads OPENAI_API_KEY from env
    return _CLIENT


def _load_cache() -> Dict[str, bool]:
    if not _CACHE_PATH.exists():
        return {}
    try:
        with _CACHE_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


_CACHE: Dict[str, bool] = _load_cache()


def _save_cache() -> None:
    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _CACHE_PATH.with_suffix(".tmp")
    with _CACHE_LOCK:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(_CACHE, f)
        tmp.replace(_CACHE_PATH)


def _cache_key(current_desc: str, prior_desc: str, model: str) -> str:
    return f"{model}||{current_desc.strip().lower()}||{prior_desc.strip().lower()}"


SYSTEM_PROMPT = """You are a radiologist's assistant. For a current radiology examination and a list of the same patient's prior examinations, decide which priors a radiologist would want to view side-by-side while reading the current study.

A prior is RELEVANT (true) if it shows the same anatomic region OR a region directly relevant to the current exam's clinical question. Almost always relevant:
  - Same modality + same body region (CT chest vs prior CT chest).
  - Cross-modality of the same region (mammogram vs breast US, breast MRI, breast biopsy).
  - Cardiac-focused current (CT coronary angio, MYO PERF, cardiac MR, ECHO) vs any chest or cardiac imaging.
  - Adjacent abdomen/pelvis pairs (read together).

A prior is NOT relevant (false) if its anatomy is unrelated:
  - CT chest vs CT abdomen/pelvis (different focal regions).
  - MRI brain vs lumbar spine.
  - Unrelated extremity imaging.
  - General CT chest / CXR vs ECHO or other cardiac-only studies (asymmetric: ECHO is only relevant when the CURRENT study is cardiac-focused).
  - PET/CT or whole-body bone scans are NOT automatically relevant — only when the current study is itself oncologic/whole-body, or PET-vs-PET / bone-scan-vs-bone-scan.

Output strict JSON only, no prose. Schema:
  {"predictions": [{"study_id": "<id>", "is_relevant": true|false}, ...]}
You MUST emit exactly one entry for every prior_studies entry, with the same study_id."""


def _build_user_prompt(case: Case) -> str:
    cur = case.current_study
    lines = [
        "Current examination:",
        f"  description: {cur.study_description}",
        f"  date: {cur.study_date or 'unknown'}",
        "",
        "Prior examinations:",
    ]
    for p in case.prior_studies:
        lines.append(
            f"  - study_id={p.study_id}  description={p.study_description!r}  date={p.study_date or 'unknown'}"
        )
    lines.append("")
    lines.append(
        "Return JSON with one prediction per prior, using the exact study_id values above."
    )
    return "\n".join(lines)


def classify_case_batched(case: Case, model: Optional[str] = None) -> Dict[str, bool]:
    """Return mapping of prior_study_id -> bool. Uses cache + one LLM call per case."""
    if not case.prior_studies:
        return {}

    model = model or _DEFAULT_MODEL
    result: Dict[str, bool] = {}
    uncached: list = []
    with _CACHE_LOCK:
        for p in case.prior_studies:
            key = _cache_key(case.current_study.study_description, p.study_description, model)
            if key in _CACHE:
                result[p.study_id] = _CACHE[key]
            else:
                uncached.append(p)

    if not uncached:
        return result

    sub_case = Case(
        case_id=case.case_id,
        patient_id=case.patient_id,
        patient_name=case.patient_name,
        current_study=case.current_study,
        prior_studies=uncached,
    )
    user_prompt = _build_user_prompt(sub_case)

    last_exc: Optional[Exception] = None
    resp = None
    for attempt in range(6):
        try:
            resp = _client().chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                temperature=0.0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            break
        except RateLimitError as e:
            last_exc = e
            # Honor server-side retry hints when present, else exponential backoff.
            wait = None
            try:
                hdr = getattr(e, "response", None)
                if hdr is not None:
                    ra = hdr.headers.get("retry-after") if hasattr(hdr, "headers") else None
                    if ra:
                        wait = float(ra)
            except Exception:
                pass
            if wait is None:
                wait = min(30.0, (1.5 ** attempt) + random.uniform(0, 1.0))
            time.sleep(wait)
        except (APIConnectionError, APIError) as e:
            last_exc = e
            time.sleep(min(10.0, (1.5 ** attempt) + random.uniform(0, 0.5)))
        except BadRequestError as e:
            raise RuntimeError(f"OpenAI bad request for case {case.case_id}: {e}") from e

    if resp is None:
        raise RuntimeError(f"OpenAI request failed for case {case.case_id} after retries: {last_exc}")

    raw = resp.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError(f"Model returned non-JSON: {raw[:200]!r}")

    preds = parsed.get("predictions") or []
    by_id = {str(p.get("study_id")): bool(p.get("is_relevant")) for p in preds if "study_id" in p}

    new_cache_entries: Dict[str, bool] = {}
    for p in uncached:
        if p.study_id in by_id:
            val = by_id[p.study_id]
            result[p.study_id] = val
            new_cache_entries[_cache_key(case.current_study.study_description, p.study_description, model)] = val

    if new_cache_entries:
        with _CACHE_LOCK:
            _CACHE.update(new_cache_entries)
        _save_cache()

    return result
