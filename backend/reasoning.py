"""
reasoning.py
------------
Placeholder implementation of the three‑step LLM reasoning pipeline.
The final production version will call an LLM (local or remote) three times:
1. Generate obvious hypotheses from vitals and doctor notes.
2. Anti‑bias step – use lab results to refute obvious hypotheses.
3. Deep detective step – combine refutations, pharmacy data and notes
   to produce the final diagnosis and an evidence chain.

For now we return a deterministic JSON structure that complies with the
contract defined in the hackathon plan. This allows the FastAPI endpoint to be
exercised and later swapped with real LLM calls.
"""
from typing import Any, Dict, List


def _static_response(case_id: str) -> Dict[str, Any]:
    """Create a static JSON response that mimics the expected output.

    The ``case_id`` is derived from the folder name (e.g. ``case_1``) and is
    inserted into the ``patient_id`` field so that each mock case looks
    distinct.
    """
    return {
        "patient_id": case_id.upper(),
        "patient_summary": f"Demo patient derived from {case_id}.",
        "false_leads": [
            {
                "hypothesis": "Obvious viral infection",
                "initial_confidence": "78%",
                "refutation_reason": "Lab results show normal WBC and CRP."
            }
        ],
        "root_cause": {
            "diagnosis": "Sample hidden cause",
            "confidence": "94%",
            "hidden_trigger": "Sample trigger from pharmacy_prescriptions."
        },
        "evidence_chain": [
            "1. Placeholder evidence step 1.",
            "2. Placeholder evidence step 2."
        ]
    }


def run_reasoning(case_data: Dict[str, Any]) -> Dict[str, Any]:
    """Public entry‑point used by the FastAPI layer.

    Parameters
    ----------
    case_data: dict
        The dictionary produced by ``correlator.parse_case``. For the stub we
        only need the directory name to generate a deterministic response.
    """
    # The ``case_data`` dict contains a ``vitals`` list; we can grab the first
    # timestamp to infer the case identifier, but the simplest approach is to
    # pass the folder name via an environment variable set by ``main.py``.
    # ``main.py`` will call this function with the raw dict and also provide
    # the ``case_id`` separately. To keep the signature unchanged we look for
    # a special key that ``main.py`` injects.
    case_id = case_data.get("_case_id", "UNKNOWN")
    return _static_response(case_id)
