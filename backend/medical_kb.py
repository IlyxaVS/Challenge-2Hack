"""Clinical knowledge base: differential hypotheses scored against real features.

Nothing here is keyed by ``case_id``. Each entry describes *what the medicine
looks like* as a set of supporting and refuting clinical signals; the engine then
matches those signals against features actually extracted from the case files. A
case that carries atropine in its pharmacy record and mydriasis in its notes
scores high on the anticholinergic entry — and a case that does not, does not.

Every entry carries:

* ``support`` — weighted signals that raise suspicion.
* ``refute``  — weighted signals that argue against it (the anti-bias payload).
* ``triggers`` — which features reveal the *hidden* cause for a root diagnosis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .case_data import CasePayload, Prescription, clean_note_text, note_stamp
from .features import ClinicalFeatures

__all__ = [
    "HypothesisTemplate",
    "ScoredHypothesis",
    "ROOT_CAUSE_TEMPLATES",
    "FALSE_LEAD_TEMPLATES",
    "BIAS_NOTES",
    "score_template",
    "rank_root_causes",
    "rank_false_leads",
    "ranked_false_leads_any",
    "ToxidromeKb",
]

#: Why the obvious diagnosis is tempting — named for the anti-bias section.
BIAS_NOTES: Dict[str, str] = {
    "viral_infection": (
        "availability heuristic plus anchoring on fever: the most common cause of "
        "tachycardia with a temperature is remembered before the toxidrome is examined"
    ),
    "influenza": (
        "anchoring on seasonality: myalgia and fever in a working adult 'must be' a "
        "respiratory virus before the muscle enzymes are checked"
    ),
    "cardiac_arrhythmia": (
        "premature closure on a single abnormal number: a fast rhythm is treated as a "
        "heart problem without asking why the heart rate rose"
    ),
    "essential_hypertension": (
        "framing on a familiar label: repeated high readings are accepted as primary "
        "hypertension instead of being read as a secondary sign of exposure"
    ),
    "overwork_burnout": (
        "search satisficing: fatigue and headache are socially explained away ('too "
        "much work') and the search stops before the exposure history is taken"
    ),
    "urinary_tract_infection": (
        "confirmation bias on a plausible source: abdominal discomfort with urinary "
        "changes is assumed infected without a clean urinalysis"
    ),
    "dehydration": (
        "availability heuristic on dry mouth: a classic fluid-loss sign is accepted "
        "without noting that sweating has stopped entirely"
    ),
    "musculoskeletal_strain": (
        "normalisation bias: muscle soreness is dismissed as exertion, so the "
        "creatine-kinase and urine colour are never re-examined"
    ),
    "anemia_unexplained": (
        "single-abnormality anchoring: low haemoglobin is labelled iron deficiency "
        "without asking what is blocking haem synthesis"
    ),
}

# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
@dataclass
class HypothesisTemplate:
    """One differential diagnosis, expressed as weighted clinical signals."""

    key: str
    diagnosis: str
    mechanism: str = ""
    #: feature name -> weight (positive evidence)
    support: Dict[str, float] = field(default_factory=dict)
    #: feature name -> weight (evidence *against*)
    refute: Dict[str, float] = field(default_factory=dict)
    #: features whose presence supplies the hidden trigger / citation
    triggers: Tuple[str, ...] = ()
    #: how to phrase the trigger when the feature is a medication
    trigger_prefix: str = ""
    #: minimum support score before the hypothesis is considered at all
    min_support: float = 3.0
    #: "obvious" answers are what the first-pass doctor would say
    category: str = "root_cause"

    @property
    def is_false_lead(self) -> bool:
        return self.category == "false_lead"


@dataclass
class ScoredHypothesis:
    template: HypothesisTemplate
    support: float = 0.0
    refutation: float = 0.0
    matched: List[str] = field(default_factory=list)
    #: (feature, citation) pairs that argue against the hypothesis
    counter_evidence: List[Tuple[str, str]] = field(default_factory=list)
    #: (feature, citation) pairs that argue for it
    supporting_evidence: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def net(self) -> float:
        return self.support - self.refutation

    @property
    def confidence(self) -> float:
        """0-100 score for "this is the real diagnosis"."""
        score = 100.0 * (1.0 - 1.0 / (1.0 + max(self.net, 0.0) / 4.0))
        return max(0.0, min(99.0, score))

    @property
    def initial_confidence(self) -> float:
        """0-100 score for "a reasonable doctor would suspect this first"."""
        # The decoy must look convincing; its refutation is applied separately.
        score = 100.0 * self.support / (self.support + 6.0)
        return max(0.0, min(92.0, score + min(self.support * 2.0, 18.0)))


def score_template(
    template: HypothesisTemplate, features: ClinicalFeatures
) -> ScoredHypothesis:
    """Weighted match of ``template`` against extracted features."""
    scored = ScoredHypothesis(template=template)

    for feature_name, weight in template.support.items():
        if features.has(feature_name):
            scored.support += weight
            scored.matched.append(feature_name)
            for citation in features.cite(feature_name):
                scored.supporting_evidence.append((feature_name, citation))

    for feature_name, weight in template.refute.items():
        if features.has(feature_name):
            scored.refutation += weight
            scored.matched.append(feature_name)
            for citation in features.cite(feature_name):
                scored.counter_evidence.append((feature_name, citation))

    return scored


def _plain(citation: str) -> str:
    """Strip a trailing ``[source]`` tag from a citation for inline prose."""
    return re.sub(r"\s*\[[^\]]*\]\s*$", "", citation).strip(" .;—–")


def _is_present(template: HypothesisTemplate, features: ClinicalFeatures) -> bool:
    return score_template(template, features).support >= template.min_support


# --------------------------------------------------------------------------- #
# root-cause templates (the hidden answers)
# --------------------------------------------------------------------------- #
ROOT_CAUSE_TEMPLATES: Tuple[HypothesisTemplate, ...] = (
    HypothesisTemplate(
        key="anticholinergic_toxidrome",
        diagnosis="Systemic anticholinergic toxicity (atropine/anticholinergic overdose)",
        mechanism=(
            "Muscarinic receptor blockade produces the classic toxidrome: "
            "mydriasis, dry mouth and skin, tachycardia, urinary retention, agitation."
        ),
        support={
            "symptom_mydriasis": 5.0,
            "symptom_dry_mouth": 4.0,
            "symptom_dry_skin": 3.0,
            "symptom_flushing": 3.0,
            "symptom_anhidrosis": 4.0,
            "symptom_blurred_vision": 4.0,
            "symptom_urinary_retention": 4.0,
            "symptom_confusion": 3.0,
            "symptom_agitation": 2.0,
            "symptom_hallucination": 3.0,
            "symptom_tachycardia": 1.0,
            "tachycardia": 3.0,
            "marked_tachycardia": 2.0,
            "abrupt_pulse_rise": 2.0,
            "low_grade_temperature": 1.5,
            "med_atropine": 7.0,
            "med_anticholinergic": 6.0,
            "med_tropicamide": 6.0,
            "med_scopolamine": 5.0,
        },
        refute={
            "high_wbc": 3.0,
            "high_crp": 3.0,
            "high_procalcitonin": 3.0,
            "positive_urine_leukocytes": 2.5,
            "symptom_diaphoresis": 4.0,   # anticholinergics block sweating
            "symptom_rhinorrhea": 2.0,
            "symptom_diarrhea": 2.5,      # the gut is dried up, not hyperactive
            "high_ck": 2.0,
            "low_hemoglobin": 1.5,
        },
        triggers=("med_atropine", "med_anticholinergic", "med_tropicamide",
                  "med_scopolamine"),
        trigger_prefix="Anticholinergic medication",
        min_support=6.0,
    ),
    HypothesisTemplate(
        key="lead_poisoning",
        diagnosis="Chronic heavy-metal poisoning (lead intoxication)",
        mechanism=(
            "Lead inhibits haem synthesis and ALAD, causing microcytic anaemia, "
            "abdominal colic, hypertension and neurocognitive symptoms; exposure is "
            "often a household renovation or contaminated water."
        ),
        support={
            "symptom_abdominal_pain": 3.5,
            "symptom_constipation": 3.0,
            "symptom_headache": 2.5,
            "symptom_memory_loss": 3.0,
            "symptom_irritability": 2.0,
            "symptom_fatigue": 2.0,
            "symptom_paresthesia": 2.5,
            "symptom_paralysis": 3.0,
            "symptom_gum_line": 5.0,
            "symptom_anemia_signs": 2.5,
            "symptom_hypertension_signs": 2.0,
            "low_hemoglobin": 3.5,
            "hypertension": 3.0,
            "high_lead": 9.0,
            "high_ala": 5.0,
            "high_zpp": 4.0,
            "symptom_renovation": 4.0,
            "symptom_workplace_exposure": 4.0,
            "med_chelation": 4.0,
        },
        refute={
            "high_crp": 2.5,
            "high_procalcitonin": 2.5,
            "med_antibiotic": 1.0,
            "symptom_fever": 1.5,
        },
        triggers=("high_lead", "high_ala", "high_zpp", "symptom_renovation",
                  "symptom_workplace_exposure"),
        trigger_prefix="Chronic exposure",
        min_support=6.0,
    ),
    HypothesisTemplate(
        key="statin_rhabdomyolysis",
        diagnosis="Drug-induced rhabdomyolysis (statin myotoxicity from a CYP3A4 interaction)",
        mechanism=(
            "A statin combined with a CYP3A4 inhibitor (macrolide, azole antifungal, "
            "fibrate) raises statin exposure, causing muscle breakdown with CK release, "
            "myoglobinuria and acute kidney injury."
        ),
        support={
            "symptom_muscle_pain": 4.5,
            "symptom_muscle_weakness": 3.5,
            "symptom_dark_urine": 5.0,
            "high_ck": 6.0,
            "high_myoglobin": 4.5,
            "positive_urine_myoglobin": 4.5,
            "high_creatinine": 3.0,
            "low_egfr": 2.5,
            "symptom_reduced_urine": 2.5,
            "med_statin": 5.0,
            "med_macrolide": 4.0,
            "med_azole": 4.0,
            "med_fibrate": 3.5,
            "drug_interaction_cyp3a4": 8.0,
        },
        refute={
            "high_troponin": 2.5,
            "symptom_chest_pain": 1.5,
            "high_wbc": 1.0,
        },
        triggers=("drug_interaction_cyp3a4", "med_statin"),
        trigger_prefix="Medication interaction",
        min_support=6.0,
    ),
    HypothesisTemplate(
        key="carbon_monoxide_poisoning",
        diagnosis="Carbon monoxide poisoning from a faulty fuel-burning appliance",
        mechanism=(
            "Carbon monoxide forms carboxyhaemoglobin and impairs oxygen delivery. "
            "Headache, dizziness and confusion can occur despite a reassuring standard "
            "pulse-oximeter reading."
        ),
        support={
            "high_carboxyhemoglobin": 10.0,
            "symptom_carbon_monoxide_exposure": 3.0,
            "symptom_household_cluster": 3.0,
            "symptom_headache": 2.0,
            "symptom_dizziness": 2.0,
            "symptom_confusion": 2.0,
            "symptom_nausea": 1.5,
        },
        refute={
            "normal_carboxyhemoglobin": 6.0,
            "high_wbc": 1.0,
        },
        triggers=("high_carboxyhemoglobin", "symptom_carbon_monoxide_exposure"),
        trigger_prefix="Carbon monoxide exposure",
        min_support=7.0,
    ),
    HypothesisTemplate(
        key="lithium_toxicity",
        diagnosis=(
            "Acute-on-chronic lithium toxicity precipitated by reduced renal clearance"
        ),
        mechanism=(
            "Lithium is cleared by the kidneys. Volume depletion and NSAID exposure can "
            "reduce its clearance, leading to a high serum level with tremor, ataxia, "
            "gastrointestinal symptoms and confusion."
        ),
        support={
            "high_lithium": 10.0,
            "drug_interaction_lithium_nsaid": 4.0,
            "med_lithium": 2.0,
            "high_creatinine": 2.0,
            "low_egfr": 2.0,
            "symptom_tremor": 3.0,
            "symptom_ataxia": 3.0,
            "symptom_nausea": 2.0,
            "symptom_confusion": 2.0,
            "symptom_dehydration_signs": 2.0,
            "symptom_diarrhea": 1.0,
        },
        refute={"normal_lithium": 6.0},
        triggers=(
            "drug_interaction_lithium_nsaid",
            "high_lithium",
            "med_lithium",
        ),
        trigger_prefix="Lithium and NSAID exposure",
        min_support=7.0,
    ),
    HypothesisTemplate(
        key="serotonin_syndrome",
        diagnosis="Serotonergic toxicity (serotonin syndrome)",
        mechanism=(
            "Serotonergic medicines can cause neuromuscular hyperactivity, autonomic "
            "instability and altered mental status; linezolid can precipitate toxicity "
            "when combined with an SSRI."
        ),
        support={
            "drug_interaction_serotonergic": 5.0,
            "med_ssri": 1.5,
            "med_linezolid": 1.5,
            "symptom_clonus": 4.0,
            "symptom_hyperreflexia": 3.0,
            "symptom_agitation": 2.0,
            "symptom_tremor": 2.5,
            "symptom_confusion": 1.5,
            "symptom_diaphoresis": 2.0,
            "symptom_diarrhea": 1.0,
            "high_fever": 2.0,
            "tachycardia": 1.5,
            "high_ck": 1.5,
            "med_opioid": 2.0,
        },
        refute={"symptom_muscle_rigidity": 2.0},
        triggers=(
            "drug_interaction_serotonergic",
            "symptom_clonus",
            "med_linezolid",
            "med_ssri",
            "med_opioid",
        ),
        trigger_prefix="Serotonergic medication interaction",
        min_support=8.0,
    ),
    HypothesisTemplate(
        key="opioid_toxicity",
        diagnosis="Opioid toxicity",
        mechanism="Opioid agonism causes miosis, respiratory depression and sedation.",
        support={
            "symptom_coma": 4.0,
            "symptom_sedation": 3.0,
            "symptom_miosis": 5.0,
            "hypoxia": 3.0,
            "med_opioid": 5.0,
            "bradycardia": 1.5,
        },
        refute={"symptom_mydriasis": 6.0, "tachycardia": 3.0, "symptom_agitation": 2.5},
        triggers=("med_opioid",),
        trigger_prefix="Opioid medication",
        min_support=6.0,
    ),
    HypothesisTemplate(
        key="hypertensive_crisis",
        diagnosis="Hypertensive emergency with target-organ strain",
        mechanism="Severe blood-pressure elevation causing headache and end-organ symptoms.",
        support={
            "hypertension": 5.0,
            "symptom_headache": 2.5,
            "symptom_blurred_vision": 2.0,
        },
        refute={
            "symptom_mydriasis": 3.0,
            "symptom_dry_mouth": 3.0,
            "symptom_urinary_retention": 2.5,
            "high_lead": 3.0,
        },
        triggers=("hypertension",),
        trigger_prefix="Blood pressure",
        min_support=6.0,
    ),
    HypothesisTemplate(
        key="acute_kidney_injury",
        diagnosis="Acute kidney injury of unclear origin",
        mechanism="Rising creatinine with falling urine output.",
        support={"high_creatinine": 5.0, "low_egfr": 3.5, "symptom_reduced_urine": 3.0},
        refute={"high_ck": 4.0, "symptom_muscle_pain": 2.5, "symptom_dark_urine": 3.0},
        triggers=("high_creatinine",),
        trigger_prefix="Renal function",
        min_support=6.0,
    ),
)


# --------------------------------------------------------------------------- #
# false-lead templates (the obvious-but-wrong answers)
# --------------------------------------------------------------------------- #
FALSE_LEAD_TEMPLATES: Tuple[HypothesisTemplate, ...] = (
    HypothesisTemplate(
        key="viral_infection",
        diagnosis="Acute viral infection / viral myocarditis",
        mechanism="Fever plus tachycardia suggests a systemic viral illness.",
        category="false_lead",
        support={
            "tachycardia": 3.0,
            "low_grade_temperature": 2.5,
            "fever": 3.5,
            "symptom_fatigue": 2.0,
            "symptom_headache": 1.5,
            "symptom_cough": 2.0,
            "symptom_sore_throat": 2.5,
            "symptom_rhinorrhea": 2.5,
            "high_esr": 1.0,
        },
        refute={
            "normal_wbc": 5.0,
            "normal_crp": 6.0,
            "normal_procalcitonin": 3.0,
            "denies_cough": 3.0,
            "denies_sore_throat": 2.5,
            "denies_rhinorrhea": 2.0,
        },
        min_support=4.0,
    ),
    HypothesisTemplate(
        key="cardiac_arrhythmia",
        diagnosis="Primary cardiac arrhythmia (paroxysmal tachycardia)",
        mechanism="An isolated fast rhythm suggests a primary conduction problem.",
        category="false_lead",
        support={
            "tachycardia": 4.0,
            "marked_tachycardia": 2.5,
            "abrupt_pulse_rise": 2.5,
            "symptom_palpitations": 3.0,
            "chest_pain": 1.5,
            "symptom_chest_pain": 1.5,
            "hypotension": 1.0,
        },
        refute={
            "normal_troponin": 4.0,
            "normal_potassium": 2.5,
            "normal_tsh": 1.5,
            "symptom_mydriasis": 3.5,
            "symptom_dry_mouth": 3.0,
            "symptom_flushing": 2.0,
            "low_hemoglobin": 1.5,
            "high_lead": 2.5,
        },
        min_support=5.0,
    ),
    HypothesisTemplate(
        key="essential_hypertension",
        diagnosis="Essential hypertension / stress-related pressure rise",
        mechanism="Repeated high readings suggest primary hypertension.",
        category="false_lead",
        support={
            "hypertension": 5.0,
            "symptom_headache": 3.0,
            "symptom_irritability": 1.5,
            "symptom_fatigue": 1.0,
        },
        refute={
            "symptom_renovation": 3.0,
            "high_lead": 3.5,
            "low_hemoglobin": 2.5,
            "symptom_gum_line": 3.0,
            "symptom_abdominal_pain": 2.0,
        },
        min_support=5.0,
    ),
    HypothesisTemplate(
        key="overwork_burnout",
        diagnosis="Overwork, exhaustion and dehydration",
        mechanism="Fatigue, headache and poor sleep are attributed to workload.",
        category="false_lead",
        support={
            "symptom_fatigue": 4.0,
            "symptom_insomnia": 2.5,
            "symptom_headache": 2.0,
            "symptom_memory_loss": 1.5,
        },
        refute={
            "high_lead": 4.0,
            "low_hemoglobin": 3.5,
            "symptom_gum_line": 3.0,
            "high_ck": 3.0,
            "symptom_renovation": 2.5,
        },
        min_support=4.0,
    ),
    HypothesisTemplate(
        key="influenza",
        diagnosis="Influenza / seasonal respiratory virus",
        mechanism="Fever, myalgia and weakness in a previously healthy adult.",
        category="false_lead",
        support={
            "fever": 3.5,
            "symptom_muscle_pain": 3.0,
            "symptom_fatigue": 2.5,
            "symptom_muscle_weakness": 2.0,
            "symptom_headache": 1.5,
            "symptom_cough": 2.0,
        },
        refute={
            "normal_wbc": 4.0,
            "normal_crp": 4.5,
            "high_ck": 4.0,
            "symptom_dark_urine": 3.5,
            "denies_cough": 2.5,
        },
        min_support=4.5,
    ),
    HypothesisTemplate(
        key="urinary_tract_infection",
        diagnosis="Urinary tract / kidney infection (pyelonephritis)",
        mechanism="Flank or abdominal discomfort with urinary changes suggests infection.",
        category="false_lead",
        support={
            "symptom_dysuria": 4.0,
            "symptom_renal_pain": 3.5,
            "positive_urine_leukocytes": 3.0,
            "high_wbc": 2.5,
            "fever": 2.0,
            "symptom_abdominal_pain": 1.5,
        },
        refute={
            "normal_wbc": 3.5,
            "normal_crp": 3.5,
            "negative_urine_leukocytes": 4.0,
            "normal_urine_leukocytes": 4.0,
            "high_ck": 3.0,
            "symptom_muscle_pain": 2.5,
        },
        min_support=4.5,
    ),
    HypothesisTemplate(
        key="dehydration",
        diagnosis="Dehydration / heat exhaustion",
        mechanism="Tachycardia with dry mucous membranes is blamed on fluid loss.",
        category="false_lead",
        support={
            "tachycardia": 3.0,
            "symptom_dry_mouth": 3.0,
            "high_urea": 2.0,
            "symptom_fatigue": 1.5,
        },
        refute={
            "symptom_mydriasis": 4.0,
            "symptom_anhidrosis": 3.5,
            "med_atropine": 4.0,
            "med_anticholinergic": 3.5,
        },
        min_support=4.5,
    ),
    HypothesisTemplate(
        key="musculoskeletal_strain",
        diagnosis="Musculoskeletal strain / overexertion",
        mechanism="Muscle soreness after activity is attributed to exertion.",
        category="false_lead",
        support={
            "symptom_muscle_pain": 4.0,
            "symptom_muscle_weakness": 2.0,
            "symptom_sports_supplement": 1.5,
        },
        refute={
            "high_ck": 6.0,
            "high_creatinine": 3.0,
            "symptom_dark_urine": 4.5,
            "drug_interaction_cyp3a4": 3.0,
        },
        min_support=4.0,
    ),
    HypothesisTemplate(
        key="anemia_unexplained",
        diagnosis="Iron-deficiency anaemia",
        mechanism="Low haemoglobin with fatigue and pallor suggests iron deficiency.",
        category="false_lead",
        support={
            "low_hemoglobin": 4.0,
            "symptom_fatigue": 2.5,
            "symptom_anemia_signs": 2.5,
        },
        refute={
            "high_lead": 5.0,
            "symptom_gum_line": 3.5,
            "symptom_abdominal_pain": 2.5,
            "symptom_renovation": 3.0,
        },
        min_support=4.0,
    ),
)


# --------------------------------------------------------------------------- #
# ranking helpers
# --------------------------------------------------------------------------- #
def rank_root_causes(
    features: ClinicalFeatures, limit: int = 4
) -> List[ScoredHypothesis]:
    """Rank root-cause candidates, best first, dropping implausible ones."""
    scored = [score_template(t, features) for t in ROOT_CAUSE_TEMPLATES]
    plausible = [
        item for item in scored
        if item.support >= item.template.min_support and item.net > 0
    ]
    plausible.sort(key=lambda item: (item.net, item.support), reverse=True)
    return plausible[:limit]


def rank_false_leads(
    features: ClinicalFeatures,
    limit: int = 3,
    *,
    require_refutation: bool = True,
) -> List[ScoredHypothesis]:
    """Rank decoys: well supported by the obvious presentation, then refuted.

    Stage 1 of the pipeline has not seen the laboratories yet, so it ranks on
    support alone (``require_refutation=False``) — that is exactly the honest
    "obvious answer" a hurried clinician produces.
    """
    scored = [score_template(t, features) for t in FALSE_LEAD_TEMPLATES]
    plausible = [
        item for item in scored
        if item.support >= item.template.min_support
        and (item.counter_evidence or not require_refutation)
    ]
    # Prefer decoys that were convincing (high support) yet clearly refuted.
    plausible.sort(
        key=lambda item: (item.support, item.refutation), reverse=True
    )
    return plausible[:limit]


def ranked_false_leads_any(
    features: ClinicalFeatures, limit: int = 3
) -> List[ScoredHypothesis]:
    """Every decoy with any support at all, ignoring ``min_support``.

    Used only to top up stage 1 when a sparse presentation leaves fewer than the
    two hypotheses the contract requires: a first-pass doctor would still offer a
    second idea, and silently emitting one is worse than naming a weaker one.
    """
    scored = [score_template(t, features) for t in FALSE_LEAD_TEMPLATES]
    scored.sort(key=lambda item: (item.support, item.refutation), reverse=True)
    return scored[:limit]


# --------------------------------------------------------------------------- #
# trigger resolution
# --------------------------------------------------------------------------- #
class ToxidromeKb:
    """Resolves the *hidden trigger* — the concrete exposure behind the diagnosis.

    The trigger must come from the case data (a real prescription row, a real lab
    result, a real note line) so that ``hidden_trigger`` is always citable.
    """

    def __init__(self, payload: CasePayload, features: ClinicalFeatures) -> None:
        self.payload = payload
        self.features = features

    def describe(self, scored: ScoredHypothesis) -> str:
        template = scored.template

        for name in template.triggers:
            # 1. A medication found in the pharmacy timeline is the best answer.
            if name.startswith("med_"):
                med_key = name[len("med_"):]
                prescriptions = self._prescriptions_for(med_key)
                if prescriptions:
                    return self._describe_prescription(
                        prescriptions[0], template.trigger_prefix
                    )
            # 2. A lab value that proves the exposure.
            if name.startswith("high_") or name.startswith("low_"):
                citation = self._citation(name)
                if citation:
                    return self._with_exposure_note(template, citation)
            # 3. An exposure documented in the notes.
            citation = self._citation(name)
            if citation:
                return citation

        # Fallback: the strongest supporting evidence is the trigger.
        for feature_name, citation in scored.supporting_evidence:
            if feature_name.startswith("med_") and citation:
                return citation
        if scored.supporting_evidence:
            return scored.supporting_evidence[0][1]
        return template.diagnosis

    def _with_exposure_note(self, template: HypothesisTemplate, lab: str) -> str:
        """Pair a confirming lab value with the documented route of exposure.

        A blood level proves the poisoning; it does not say where the poison came
        from. When the notes record an exposure mechanism, cite both.
        """
        for name in template.triggers:
            if not name.startswith("symptom_"):
                continue
            citations = [
                c for c in self.features.cite(name) if "doctor_notes.txt" in c
            ]
            if not citations:
                continue
            exposure = clean_note_text(citations[0])
            if exposure:
                exposure = exposure[:1].upper() + exposure[1:]
            return f"{exposure} — confirmed by {lab}"
        return lab

    def _citation(self, feature_name: str) -> str:
        citations = self.features.cite(feature_name)
        return citations[0] if citations else ""

    def _prescriptions_for(self, med_key: str) -> List[Prescription]:
        from .features import MED_KEYWORDS

        keywords = MED_KEYWORDS.get(med_key, ())
        if not keywords:
            return []
        matches: List[Prescription] = []
        for item in self.payload.prescriptions:
            haystack = " ".join(
                part for part in (item.drug, item.note, item.dose, item.route)
                if part
            ).lower()
            if any(keyword in haystack for keyword in keywords):
                matches.append(item)
        # Earliest prescription is the plausible trigger.
        matches.sort(key=lambda item: item.timestamp)
        return matches

    def _describe_prescription(self, item: Prescription, prefix: str) -> str:
        drug = item.drug or item.note or "unknown drug"
        bits: List[str] = []
        if item.timestamp:
            bits.append(item.timestamp)
        if item.dose:
            bits.append(item.dose)
        if item.route:
            bits.append(item.route)
        if item.prescriber:
            bits.append(f"prescribed by {item.prescriber}")
        if item.source:
            bits.append(item.source)
        detail = ", ".join(bits)

        label = prefix or "Medication"
        core = f"{label}: {drug}"
        if detail:
            core = f"{core} ({detail})"
        return f"{core} [pharmacy_prescriptions.csv]"
