"""FastAPI endpoint for the relevant-priors challenge.

POST /predict accepts the challenge schema and returns one prediction per
prior in the request. Uses the hybrid predictor (heuristic + batched LLM)
with the on-disk cache shared with offline eval.
"""
from __future__ import annotations
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from schemas import Case, PredictRequest, PredictResponse, Prediction, Study
from heuristic import heuristic_score
from llm_client import classify_case_batched


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("relevant-priors")


AMBIG_LOW = float(os.getenv("AMBIG_LOW", "0.15"))
AMBIG_HIGH = float(os.getenv("AMBIG_HIGH", "0.92"))
WORKERS = int(os.getenv("WORKERS", "4"))


app = FastAPI(title="Relevant Priors API", version="1.0")


def _process_case(case: Case) -> List[Tuple[str, str, bool]]:
    """Hybrid predict for a single case: heuristic for confident, LLM for ambiguous."""
    out: List[Tuple[str, str, bool]] = []
    ambiguous: List[Study] = []

    for prior in case.prior_studies:
        s, _ = heuristic_score(
            case.current_study.study_description,
            prior.study_description,
            case.current_study.study_date,
            prior.study_date,
        )
        if s <= AMBIG_LOW:
            out.append((case.case_id, prior.study_id, False))
        elif s >= AMBIG_HIGH:
            out.append((case.case_id, prior.study_id, True))
        else:
            ambiguous.append(prior)

    if ambiguous:
        sub = Case(
            case_id=case.case_id,
            patient_id=case.patient_id,
            patient_name=case.patient_name,
            current_study=case.current_study,
            prior_studies=ambiguous,
        )
        try:
            preds = classify_case_batched(sub)
        except Exception as e:
            log.warning("LLM failed for case %s: %s — falling back to heuristic", case.case_id, e)
            preds = {}
        for prior in ambiguous:
            p = preds.get(prior.study_id)
            if p is None:
                s, _ = heuristic_score(
                    case.current_study.study_description,
                    prior.study_description,
                    case.current_study.study_date,
                    prior.study_date,
                )
                p = s >= 0.5
            out.append((case.case_id, prior.study_id, bool(p)))

    return out


@app.get("/")
def root():
    return {"status": "ok", "service": "relevant-priors", "version": "1.0"}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    n_cases = len(req.cases)
    n_priors = sum(len(c.prior_studies) for c in req.cases)
    t0 = time.time()
    log.info("rid=%s recv cases=%d priors=%d", rid, n_cases, n_priors)

    predictions: List[Prediction] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(_process_case, c): c for c in req.cases}
        for fut in as_completed(futures):
            case = futures[fut]
            try:
                triples = fut.result()
            except Exception as e:
                log.exception("rid=%s case=%s failed: %s — using heuristic-only", rid, case.case_id, e)
                triples = []
                for prior in case.prior_studies:
                    s, _ = heuristic_score(
                        case.current_study.study_description,
                        prior.study_description,
                        case.current_study.study_date,
                        prior.study_date,
                    )
                    triples.append((case.case_id, prior.study_id, s >= 0.5))
            for case_id, study_id, val in triples:
                predictions.append(Prediction(
                    case_id=case_id, study_id=study_id, predicted_is_relevant=val,
                ))

    elapsed = time.time() - t0
    log.info("rid=%s done cases=%d priors=%d preds=%d elapsed=%.2fs",
             rid, n_cases, n_priors, len(predictions), elapsed)

    return PredictResponse(predictions=predictions)


@app.exception_handler(Exception)
def unhandled(_: Request, exc: Exception):
    log.exception("unhandled: %s", exc)
    return JSONResponse(status_code=500, content={"error": str(exc)})
