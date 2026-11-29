"""Clinical feature extraction from a :class:`~backend.case_data.CasePayload`.

This turns messy, partially missing case data into a flat set of named clinical
signals that the reasoning engine (and the offline heuristic reasoner) can score.
Every feature keeps the citation that produced it, which is what makes the
"explainability" criterion achievable: the evidence chain is assembled from
signals that actually fired, never from a template.

The extractor is deliberately tolerant — units differ between cases
(creatinine in mg/dL vs µmol/L), text is bilingual, and ~70% of the fields are
noise or missing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .case_data import (
    CasePayload,
    LabFinding,
    Prescription,
    clause_for,
    note_stamp,
    to_float,
)

__all__ = [
    "ClinicalFeatures",
    "extract_features",
    "canonical_lab_name",
    "MED_KEYWORDS",
    "SYMPTOM_KEYWORDS",
]

# --------------------------------------------------------------------------- #
# vocabularies
# --------------------------------------------------------------------------- #
#: Ingredient/class keywords. A hit anywhere in the prescription timeline sets
#: ``med:<key>`` so the knowledge base can reason about interactions.
MED_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "atropine": ("atropine", "атропін", "атропин"),
    "tropicamide": ("tropicamide", "тропікамід"),
    "scopolamine": ("scopolamine", "hyoscine", "скополамін"),
    "anticholinergic": (
        "anticholinergic", "oxybutynin", "oxybutinin", "tolterodine", "solifenacin",
        "dicyclomine", "dicycloverine", "benztropine", "trihexyphenidyl",
        "antihistamine", "diphenhydramine", "promethazine", "chlorpheniramine",
        "hydroxyzine", "amitriptyline", "nortriptyline", "imipramine", "clomipramine",
    ),
    "statin": (
        "statin", "atorvastatin", "rosuvastatin", "simvastatin", "lovastatin",
        "pravastatin", "fluvastatin", "pitavastatin", "аторвастатин", "розувастатин",
        "симвастатин",
    ),
    "fibrate": ("fibrate", "fenofibrate", "gemfibrozil", "bezafibrate"),
    "macrolide": (
        "macrolide", "clarithromycin", "azithromycin", "erythromycin",
        "roxithromycin", "spiramycin", "кларитроміцин", "азитроміцин",
    ),
    "azole": (
        "azole", "itraconazole", "ketoconazole", "fluconazole", "voriconazole",
        "posaconazole", "miconazole", "antifungal", "итраконазол", "ітраконазол",
        "флуконазол", "протигрибков",
        "ketoconazol", "clotrimazole",
    ),
    "antibiotic": (
        "antibiotic", "amoxicillin", "amoxiclav", "augmentin", "ceftriaxone",
        "cefuroxime", "ciprofloxacin", "levofloxacin", "moxifloxacin", "doxycycline",
        "tetracycline", "gentamicin", "azithromycin", "clarithromycin",
        "nitrofurantoin", "fosfomycin", "trimethoprim", "co-trimoxazole",
        "антибіотик", "антибиотик", "амоксицилін", "цефтріаксон",
    ),
    "ace_inhibitor": (
        "ace inhibitor", "enalapril", "lisinopril", "ramipril", "perindopril",
        "captopril", "zofenopril", "trandolapril", "еналаприл", "лізиноприл",
    ),
    "arb": ("sartan", "losartan", "valsartan", "telmisartan", "candesartan", "olmesartan"),
    "diuretic": (
        "diuretic", "furosemide", "hydrochlorothiazide", "spironolactone",
        "indapamide", "torasemide", "torsemide", "фуросемід",
    ),
    "beta_blocker": (
        "beta blocker", "bisoprolol", "metoprolol", "atenolol", "nebivolol",
        "carvedilol", "propranolol", "бісопролол", "метопролол",
    ),
    "calcium_channel_blocker": (
        "amlodipine", "nifedipine", "verapamil", "diltiazem", "lerkanidipine",
        "lercanidipine", "амлодипін",
    ),
    "opioid": ("opioid", "morphine", "tramadol", "codeine", "fentanyl", "oxycodone"),
    "lithium": ("lithium", "lithium carbonate"),
    "ssri": (
        "ssri", "sertraline", "fluoxetine", "citalopram", "escitalopram",
        "paroxetine", "fluvoxamine",
    ),
    "linezolid": ("linezolid",),
    "benzodiazepine": (
        "benzodiazepine", "diazepam", "lorazepam", "alprazolam", "phenazepam",
        "gidazepam", "сибазон",
    ),
    "nsaid": (
        "nsaid", "ibuprofen", "diclofenac", "naproxen", "ketorolac", "nimesulide",
        "meloxicam", "аспірин", "aspirin", "acetylsalicylic",
    ),
    "paracetamol": ("paracetamol", "acetaminophen", "панадол", "парацетамол"),
    "ppi": ("omeprazole", "pantoprazole", "esomeprazole", "lansoprazole", "омепразол"),
    "levothyroxine": ("levothyroxine", "euthyrox", "l-thyroxine", "тироксин"),
    "metformin": ("metformin", "метформін"),
    "insulin": ("insulin", "інсулін"),
    "corticosteroid": ("prednisolone", "prednisone", "dexamethasone", "methylprednisolone"),
    "chelation": ("chelation", "succimer", "dimercaptosuccinic", "edetate", "calcium edta",
                  "unithiol", "dmsa", "penicillamine"),
    "vitamin": ("vitamin", "thiamine", "pyridoxine", "cyanocobalamin", "folate",
                "вітамін"),
    "herbal": ("herbal", "supplement", "ginkgo", "ginseng", "creatine", "bcaa",
               "protein", "спортивне харчування"),
}

#: Symptom/sign keywords. A hit in doctor notes sets ``symptom:<key>``.
SYMPTOM_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "mydriasis": (
        "dilated pupil", "dilated pupils", "mydriasis", "розширен", "расширен",
        "non-reactive pupil", "nonreactive pupil", "midriasis",
    ),
    "miosis": (
        "pinpoint pupil", "pinpoint pupils", "miosis", "miotic", "miotic pupils",
        "constricted pupil", "constricted pupils", "звужені зіниці", "суженные зрачки",
    ),
    "sedation": (
        "drowsy", "drowsiness", "sedated", "somnolen", "obtunded", "sleepy",
        "сонлив", "загальмован", "оглушен",
    ),
    "blurred_vision": (
        "blurred vision", "blurring of vision", "vision blurring", "diplopia",
        "розмит", "нечітк", "нечетк", "двоїння", "двоение",
    ),
    "dry_mouth": ("dry mouth", "xerostomia", "сухість у роті", "сухость во рту"),
    "dry_skin": ("dry skin", "суха шкіра", "сухая кожа"),
    "flushing": ("flushed", "flushing", "гіперемія", "гиперемия", "red face",
                 "erythema of the face"),
    "anhidrosis": ("no sweat", "anhidrosis", "hot dry skin", "dry and hot",
                   "відсутнє потовиділення"),
    "diaphoresis": ("diaphoresis", "sweating", "hyperhidrosis", "пітливість",
                    "потливость", "cold sweat"),
    "urinary_retention": (
        "urinary retention", "cannot urinate", "inability to void", "no urine output",
        "затримка сечі", "задержка мочи", "oliguria", "олигурия",
    ),
    "confusion": ("confus", "deliri", "disorient", "сплутан", "спутан",
                  "дезорієнт", "дезориент", "altered mental status"),
    "agitation": ("agitat", "restless", "anxious", "тривог", "тревог", "неспокій"),
    "hallucination": ("hallucinat", "галюцин", "галлюцин"),
    "seizure": ("seizure", "convuls", "судом", "епілепт"),
    "coma": ("coma", "unresponsive", "ступор", "кома", "sopor"),
    "muscle_pain": ("muscle pain", "myalgia", "muscle ache", "muscle soreness",
                    "біль у м'язах", "боль в мышцах", "міалгія", "миалгия"),
    "muscle_weakness": (
        "muscle weakness", "proximal weakness", "generalized weakness",
        "generalised weakness", "grip weakness", "limb weakness", "weakness in the legs",
        "cannot climb stairs", "м'язова слабкість", "мышечная слабость",
        "слабкість у кінцівках", "слабость в конечностях",
    ),
    "dark_urine": ("dark urine", "cola-colored", "cola coloured", "tea-colored urine",
                   "brown urine", "темна сеча", "темная моча", "сеча кольору чаю"),
    "reduced_urine": ("decreased urination", "reduced urine", "oliguria", "мало сечі"),
    "renal_pain": ("flank pain", "loin pain", "біль у попереку", "боль в пояснице",
                   "renal colic"),
    "dysuria": ("dysuria", "burning on urination", "painful urination", "печіння",
                "резь при мочеиспускании"),
    "fever": ("fever", "febrile", "temperature rise", "лихоманк", "температура",
              "жар", "hyperthermia"),
    "cough": ("cough", "кашел", "сухий кашель"),
    "sore_throat": ("sore throat", "pharyngitis", "біль у горлі", "боль в горле"),
    "rhinorrhea": ("runny nose", "rhinorrhea", "нежить", "насморк", "nasal congestion"),
    "dyspnea": ("dyspnea", "dyspnoea", "shortness of breath", "задишк", "одышк"),
    "chest_pain": ("chest pain", "біль у грудях", "боль в груди", "cardialgia"),
    "palpitations": ("palpitation", "heart racing", "відчуття серцебиття",
                     "сердцебиение", "tachycardia sensation"),
    "headache": ("headache", "головний біль", "головная боль", "цефалгія"),
    "dizziness": ("dizziness", "dizzy", "vertigo", "lightheaded", "запамороч"),
    "abdominal_pain": ("abdominal pain", "epigastric", "біль у животі",
                       "боль в животе", "colic", "колік", "колик"),
    "nausea": ("nausea", "vomit", "нудот", "тошнот", "блювот"),
    "constipation": ("constipation", "закреп", "constipated"),
    "diarrhea": ("diarrhea", "diarrhoea", "пронос", "понос"),
    "paralysis": ("paresis", "paralysis", "palsy", "wrist drop", "foot drop",
                  "парез", "параліч", "паралич"),
    "paresthesia": ("paresthesia", "paraesthesia", "numbness", "tingling",
                    "оніміння", "онемение"),
    "tremor": ("tremor", "тремор", "тремтіння"),
    "ataxia": (
        "ataxia", "gait disturbance", "unsteady gait", "broad-based gait",
        "атаксія", "порушення ходи",
    ),
    "clonus": ("clonus", "клонус"),
    "hyperreflexia": (
        "hyperreflexia", "brisk reflexes", "brisk lower-limb reflex",
        "brisk lower limb reflex", "гіперрефлекс",
    ),
    "muscle_rigidity": ("muscle rigidity", "lead-pipe rigidity", "ригідність м'язів"),
    "dehydration_signs": (
        "dehydrated", "dehydration", "poor fluid intake", "poor oral intake",
        "volume depletion", "reduced fluid intake",
    ),
    "carbon_monoxide_exposure": (
        "carbon monoxide", "co alarm", "gas boiler", "blocked flue",
        "faulty heater", "boiler exhaust",
    ),
    "household_cluster": (
        "partner also has a headache", "family member has the same symptoms",
        "another resident reported headache", "multiple household members",
    ),
    "memory_loss": ("memory loss", "forgetful", "cognitive decline", "погіршення пам'яті",
                    "ухудшение памяти"),
    "irritability": ("irritab", "дратівлив", "раздражительн"),
    "insomnia": ("insomnia", "безсоння", "бессонница"),
    "fatigue": ("fatigue", "lethargy", "malaise", "втомлюван", "утомляем",
                "нездужання", "exhausted", "constantly tired"),
    "weight_loss": ("weight loss", "схуднення", "похудание", "lost weight"),
    "anemia_signs": ("pale", "pallor", "блід", "бледн", "anemia"),
    "gum_line": ("lead line", "gum discoloration", "burton line", "blue line on gums",
                 "смуга на яснах", "кайма на деснах"),
    "hypertension_signs": ("high blood pressure", "hypertension", "гіпертензія",
                           "гипертензия", "elevated bp", "fluctuating blood pressure",
                           "labile blood pressure", "blood pressure swings",
                           "коливання тиску"),
    "sports_supplement": ("supplement", "protein shake", "creatine", "bcaa",
                          "спортивне харчування", "спортивное питание"),
    "renovation": ("renovat", "repair work", "old paint", "peeling paint",
                   "ремонт", "стара фарба", "старая краска", "construction",
                   "будівництво", "строительство", "lead pipe", "свинець", "свинец",
                   "sanding", "scraping paint", "layers of paint", "lead-based paint"),
    "workplace_exposure": ("factory", "battery plant", "smelter", "soldering",
                           "завод", "акумулятор", "пайка"),
    "alcohol": ("alcohol", "алкогол", "beer", "wine", "спиртн"),
    "smoking": ("smok", "куріння", "курение", "cigarette"),
}

_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|absent|denies|denied|negative\s+for|no\s+signs?\s+of|"
    r"немає|нема|відсутн\w*|без|не\s+виявлено|негативн\w*|нет|отсутств\w*)\b",
    re.IGNORECASE,
)


_NEGATION_PREFIX_RE = re.compile(
    r"^(?:no|not|without|cannot|can\s+not|absence\s+of|denies|немає|без)\b",
    re.IGNORECASE,
)


def _is_negated(line: str, keyword: str) -> bool:
    """True when ``keyword`` sits inside a negated clause of ``line``.

    Negation is scoped to the comma/semicolon clause that contains the keyword, so
    "dilated pupils, dry skin; no sweating" marks *sweating* as denied and leaves
    the pupillary finding intact. A whole-line test would wipe out the toxidrome.

    Some keywords are themselves phrased negatively ("no sweating" is a *positive*
    finding of anhidrosis), so a leading negation inside the keyword is never
    treated as a denial of the finding.
    """
    if _NEGATION_PREFIX_RE.match(keyword.strip()):
        return False

    lowered = line.lower()
    position = lowered.find(keyword.lower())
    if position < 0:
        return False

    boundaries = [0]
    boundaries.extend(index + 1 for index, char in enumerate(lowered)
                      if char in ",;." or lowered.startswith(" — ", index)
                      or lowered.startswith(" - ", index))
    boundaries.append(len(lowered) + 1)
    start = max(b for b in boundaries if b <= position)
    end = min(b for b in boundaries if b > position)
    clause = lowered[max(0, start - 1) : end]
    return bool(_NEGATION_RE.search(clause))

#: Keywords that imply a negative (normal) finding when they appear near a lab name.
_NORMAL_WORDS = ("normal", "negative", "within normal", "unremarkable", "норма",
                 "негативн", "neg", "wnl")


@dataclass
class ClinicalFeatures:
    """Flat, citable clinical signal set for one patient."""

    flags: Dict[str, bool] = field(default_factory=dict)
    values: Dict[str, float] = field(default_factory=dict)
    texts: Dict[str, str] = field(default_factory=dict)
    evidence: Dict[str, List[str]] = field(default_factory=dict)

    # -- access ----------------------------------------------------------- #
    def has(self, name: str) -> bool:
        return bool(self.flags.get(name))

    def value(self, name: str) -> Optional[float]:
        return self.values.get(name)

    def any_of(self, *names: str) -> bool:
        return any(self.flags.get(name) for name in names)

    def add_flag(self, name: str, value: bool = True, evidence: str = "") -> None:
        if value:
            self.flags[name] = True
            if evidence:
                self.evidence.setdefault(name, [])
                if evidence not in self.evidence[name]:
                    self.evidence[name].append(evidence)
        else:
            self.flags.setdefault(name, False)

    def remove_flag(self, name: str) -> None:
        self.flags.pop(name, None)
        self.evidence.pop(name, None)

    def add_value(self, name: str, value: Optional[float], evidence: str = "") -> None:
        if value is None:
            return
        self.values[name] = float(value)
        if evidence:
            self.evidence.setdefault(name, [])
            if evidence not in self.evidence[name]:
                self.evidence[name].append(evidence)

    def cite(self, *names: str, limit: int = 1) -> List[str]:
        """Return up to ``limit`` citations for the first name that has any."""
        for name in names:
            citations = self.evidence.get(name)
            if citations:
                return citations[:limit]
        return []

    def active(self) -> List[str]:
        return sorted(name for name, value in self.flags.items() if value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flags": dict(sorted(self.flags.items())),
            "values": dict(sorted(self.values.items())),
            "texts": dict(self.texts),
        }


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
def extract_features(payload: CasePayload) -> ClinicalFeatures:
    """Derive all clinically meaningful signals from a case payload."""
    features = ClinicalFeatures()
    _extract_vitals(payload, features)
    _extract_labs(payload, features)
    _extract_medications(payload, features)
    _extract_notes(payload, features)
    return features


def _cite(description: str, file_name: str) -> str:
    return f"{description} [{file_name}]" if file_name else description


# ------------------------------- vitals -------------------------------- #
def _extract_vitals(payload: CasePayload, features: ClinicalFeatures) -> None:
    triage = payload.triage_vitals()
    pulses = [s for s in payload.vitals if s.pulse is not None]
    temps = [s for s in payload.vitals if s.temperature is not None]
    systolic = [s for s in payload.vitals if s.systolic is not None]

    for name in ("baseline_pulse", "peak_pulse", "pulse_delta", "baseline_temp",
                 "peak_temp", "min_sbp", "max_sbp"):
        value = triage.get(name)
        if value is not None:
            features.add_value(name, float(value))

    if pulses:
        baseline = pulses[0]
        peak = max(pulses, key=lambda s: s.pulse or 0)
        features.add_value("baseline_pulse", baseline.pulse, _cite(
            f"Baseline heart rate {baseline.pulse:g} bpm"
            + (f" at {baseline.timestamp}" if baseline.timestamp else ""),
            "vitals.csv",
        ))
        if peak.pulse is not None and peak.pulse > 100:
            features.add_flag(
                "tachycardia", True,
                _cite(
                    f"Heart rate {peak.pulse:g} bpm"
                    + (f" at {peak.timestamp}" if peak.timestamp else "")
                    + (f" (baseline {baseline.pulse:g} bpm)" if baseline.pulse else ""),
                    "vitals.csv",
                ),
            )
        if peak.pulse is not None and peak.pulse >= 120:
            features.add_flag("marked_tachycardia", True, _cite(
                f"Heart rate reached {peak.pulse:g} bpm", "vitals.csv"))
        if peak.pulse is not None and peak.pulse < 60:
            features.add_flag("bradycardia", True, _cite(
                f"Heart rate {peak.pulse:g} bpm", "vitals.csv"))
        if baseline.pulse and peak.pulse and peak.pulse - baseline.pulse >= 25:
            features.add_flag("abrupt_pulse_rise", True, _cite(
                f"Heart rate rose from {baseline.pulse:g} to {peak.pulse:g} bpm",
                "vitals.csv",
            ))

    if temps:
        peak_temp = max(temps, key=lambda s: s.temperature or 0)
        if peak_temp.temperature is not None and peak_temp.temperature >= 38.0:
            features.add_flag("fever", True, _cite(
                f"Temperature {peak_temp.temperature:g}C"
                + (f" at {peak_temp.timestamp}" if peak_temp.timestamp else ""),
                "vitals.csv",
            ))
        if peak_temp.temperature is not None and 37.2 <= peak_temp.temperature < 38.0:
            features.add_flag("low_grade_temperature", True, _cite(
                f"Temperature {peak_temp.temperature:g}C", "vitals.csv"))
        if peak_temp.temperature is not None and peak_temp.temperature >= 38.5:
            features.add_flag("high_fever", True, _cite(
                f"Temperature {peak_temp.temperature:g}C", "vitals.csv"))

    if systolic:
        peak_bp = max(systolic, key=lambda s: s.systolic or 0)
        low_bp = min(systolic, key=lambda s: s.systolic or 0)
        if peak_bp.systolic is not None and peak_bp.systolic >= 140:
            features.add_flag("hypertension", True, _cite(
                f"Blood pressure {peak_bp.systolic:g}"
                + (f"/{peak_bp.diastolic:g}" if peak_bp.diastolic else "")
                + (f" mmHg at {peak_bp.timestamp}" if peak_bp.timestamp else ""),
                "vitals.csv",
            ))
        if low_bp.systolic is not None and low_bp.systolic < 100:
            features.add_flag("hypotension", True, _cite(
                f"Blood pressure fell to {low_bp.systolic:g} mmHg",
                "vitals.csv",
            ))

    spo2 = [s for s in payload.vitals if s.spo2 is not None]
    if spo2 and min(s.spo2 or 100 for s in spo2) < 94:
        worst = min(spo2, key=lambda s: s.spo2 or 100)
        features.add_flag("hypoxia", True, _cite(
            f"SpO2 {worst.spo2:g}%", "vitals.csv"))


# -------------------------------- labs --------------------------------- #
#: canonical lab aliases -> (feature value key, unit handling)
_LAB_ALIASES: Dict[str, Tuple[str, ...]] = {
    "wbc": ("wbc", "white blood", "leukocyt", "лейкоцит", "leucocyt"),
    "crp": ("crp", "c-reactive", "c reactive", "срб", "с-реактив"),
    "esr": ("esr", "sed rate", "шое", "швидкість осідання"),
    "procalcitonin": ("procalcitonin", "прокальцитонін"),
    "hemoglobin": ("hemoglobin", "haemoglobin", "hgb", "hb", "гемоглобін"),
    "platelets": ("platelet", "thrombocyt", "тромбоцит"),
    "creatinine": ("creatinine", "креатинін", "креатинин"),
    "urea": ("urea", "bun", "сечовина", "мочевина"),
    "egfr": ("egfr", "gfr", "швидкість клубочкової фільтрації"),
    "potassium": ("potassium", "калій", "калий", "k+"),
    "sodium": ("sodium", "натрій", "натрий", "na+"),
    "calcium": ("calcium", "кальцій", "кальций"),
    "glucose": ("glucose", "глюкоза", "цукор"),
    "ck": ("creatine kinase", "creatine phosphokinase", "ck-", "ck ", "cpk",
           "креатинкіназа", "креатинфосфокіназа"),
    "myoglobin": ("myoglobin", "міоглобін", "миоглобин"),
    "troponin": ("troponin", "тропонін", "тропонин"),
    "alt": ("alt", "alanine", "алт", "аланінамінотрансфераза"),
    "ast": ("ast", "aspartate", "аст", "аспартатамінотрансфераза"),
    "ggt": ("ggt", "gamma-glutamyl", "ггт"),
    "bilirubin": ("bilirubin", "білірубін", "билирубин"),
    "alkaline_phosphatase": ("alkaline phosphatase", "alp", "лужна фосфатаза"),
    "tsh": ("tsh", "thyroid stimulating", "ттг", "тиреотроп"),
    "t4": ("free t4", "ft4", "тироксин вільний"),
    "lead": ("blood lead", "lead level", "pb level", "свинець", "свинец",
             "plumbum", "bll"),
    "lithium": ("lithium level", "serum lithium", "lithium"),
    "carboxyhemoglobin": (
        "carboxyhemoglobin", "carboxyhaemoglobin", "cohb",
    ),
    "urine_lead": ("urine lead", "свинець у сечі"),
    "ala": ("aminolevulinic", "ala-", "дельта-амінолевулінова"),
    "zpp": ("zinc protoporphyrin", "zpp", "протопорфірин"),
    "urine_protein": ("urine protein", "proteinuria", "білок у сечі",
                      "протеїнурія", "белок в моче"),
    "urine_blood": ("urine blood", "hematuria", "гематурія", "кров у сечі",
                    "эритроцит"),
    "urine_myoglobin": ("urine myoglobin", "міоглобін у сечі"),
    "urine_ketones": ("ketone", "кетон"),
    "urine_leukocytes": ("urine leukocyte", "pyuria", "лейкоцит у сечі",
                         "leukocyte esterase", "leucocyte esterase"),
    "urine_nitrites": ("nitrite", "нітрит"),
    "urine_specific_gravity": ("specific gravity", "питома вага"),
    "ph": ("ph", "ph "),
    "coagulation": ("inr", "aptt", "d-dimer", "фібриноген"),
    "bicarbonate": ("bicarbonate", "hco3", "бікарбонат"),
    "amylase": ("amylase", "lipase", "амілаза", "ліпаза"),
    "ldh": ("ldh", "lactate dehydrogenase", "лдг"),
}

#: Features that should only fire above a threshold (in canonical units).
_LAB_THRESHOLDS: Dict[str, float] = {
    "wbc": 11.0,          # x10^9/L
    "crp": 10.0,          # mg/L
    "esr": 30.0,          # mm/h
    "procalcitonin": 0.5,  # ng/mL
    "creatinine": 1.3,    # mg/dL (µmol/L handled separately)
    "urea": 8.0,          # mmol/L
    "potassium": 5.2,     # mmol/L
    "ck": 500.0,          # U/L
    "myoglobin": 200.0,   # ng/mL
    "troponin": 0.04,     # ng/mL
    "alt": 60.0,
    "ast": 60.0,
    "bilirubin": 25.0,    # µmol/L
    "tsh": 4.5,
    "lead": 5.0,          # µg/dL — adult BLL reference value (NIOSH/ACGIH)
    "lithium": 1.2,       # mmol/L
    "carboxyhemoglobin": 3.0,  # %; elevated for a non-smoker
    "ala": 6.0,           # mg/L
    "ldh": 280.0,
    "amylase": 120.0,
}

_LOW_THRESHOLDS: Dict[str, float] = {
    "hemoglobin": 120.0,  # g/L (also handles g/dL below)
    "platelets": 150.0,   # x10^9/L
    "sodium": 135.0,
    "potassium": 3.5,
    "calcium": 2.1,
    "bicarbonate": 22.0,
    "egfr": 60.0,
    "glucose": 3.5,
    "tsh": 0.4,
}


#: Analytes whose canonical name depends on which panel they came from. A bare
#: "Leukocytes" is a blood count on a blood panel and a dipstick result on a
#: urinalysis; resolving it by name alone silently rewrote one as the other.
_PANEL_ALIASES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "urine": {
        "urine_leukocytes": ("leukocyte", "leucocyte", "wbc", "pus cell",
                             "лейкоцит"),
        "urine_nitrites": ("nitrite", "нітрит"),
        "urine_protein": ("protein", "білок", "белок"),
        "urine_ketones": ("ketone", "кетон"),
        "urine_blood": ("blood", "erythrocyte", "rbc", "кров", "эритроцит"),
    },
}


def canonical_lab_name(lab: LabFinding) -> Optional[str]:
    """The canonical feature name a raw lab maps to, ignoring its value.

    Resolution is panel-aware: a bare ``"Leukocytes"`` is a blood count on a
    haematology panel but a dipstick esterase on a urinalysis, so the name alone
    is not enough to decide what was measured.
    """
    name = lab.name.lower()

    panel_aliases = _PANEL_ALIASES.get((lab.category or "").strip().lower())
    if panel_aliases:
        for canonical, aliases in panel_aliases.items():
            if any(alias in name for alias in aliases):
                return canonical

    for canonical, aliases in _LAB_ALIASES.items():
        if canonical == "ph":
            if name.strip() == "ph" or name.startswith("urine ph") or name.startswith("ph "):
                return canonical
            continue
        if canonical == "ck":
            # "CK-MB" is a different analyte; only accept the total CK assay.
            if "mb" in name and "ck" in name:
                continue
        if canonical == "hemoglobin":
            # "HbA1c" and "glycated haemoglobin" are a different analyte; the
            # bare "hb" alias would otherwise swallow them as a haemoglobin count.
            if (
                "a1c" in name
                or "glycat" in name
                or "glicat" in name
                or "carboxy" in name
            ):
                continue
        if canonical == "lead":
            # A bare "lead" key is the blood level; "urine lead" is a different
            # specimen and must fall through to its own entry below.
            if "urine" in name or "сечі" in name:
                continue
            if name.strip() == "lead" or any(alias in name for alias in aliases):
                return canonical
            continue
        if any(alias in name for alias in aliases):
            return canonical
    return None


def _canonical_lab(lab: LabFinding) -> Tuple[Optional[str], Optional[float]]:
    """Map a raw lab name onto a canonical feature name + normalized value."""
    canonical = canonical_lab_name(lab)
    if canonical is None:
        return None, lab.numeric
    return canonical, _normalize_lab_value(canonical, lab.numeric, lab.unit)


def _normalize_lab_value(canonical: str, value: Optional[float],
                         unit: str) -> Optional[float]:
    if value is None:
        return None
    unit_l = (unit or "").lower()

    if canonical == "creatinine":
        # >20 implies µmol/L (mg/dL never exceeds ~20 in a living patient).
        if value > 20 or "µmol" in unit_l or "umol" in unit_l or "мкмоль" in unit_l:
            return value / 88.4
        return value
    if canonical == "urea":
        if value > 60 and ("mg" in unit_l or "мг" in unit_l):
            return value / 6.0
        if value > 60:
            return value / 2.8  # mg/dL BUN -> mmol/L
        return value
    if canonical == "hemoglobin":
        # g/dL (12-17) vs g/L (120-170)
        return value * 10.0 if value < 25 else value
    if canonical == "glucose":
        if value > 40 and ("mg" in unit_l or value > 40):
            return value / 18.0
        return value
    if canonical == "bilirubin":
        return value * 17.1 if value < 8 else value
    if canonical == "calcium":
        return value / 4.0 if value > 4.0 else value
    if canonical == "ck":
        return value
    return value


def _extract_labs(payload: CasePayload, features: ClinicalFeatures) -> None:
    if not payload.labs:
        return

    seen: Dict[str, Tuple[str, int]] = {}
    for lab in payload.labs:
        canonical, value = _canonical_lab(lab)
        if canonical is None:
            continue

        text = f"{lab.value}{(' ' + lab.unit) if lab.unit else ''}".strip()
        reference = f", ref {lab.reference}" if lab.reference else ""
        flag = f", {lab.flag}" if lab.flag else ""
        citation = _cite(f"{lab.name} {text}{reference}{flag}".strip(), "lab_results.json")

        if value is not None:
            features.add_value(f"lab_{canonical}", value, citation)
        features.texts[f"lab_raw_{canonical}"] = lab.value

        # A dipstick result is qualitative, so text decides before the numeric
        # thresholds do. Otherwise "Blood positive" is filed as "normal".
        qualitative = canonical.startswith("urine_")
        positive_text = qualitative and _is_positive_text(lab.value)

        high_threshold = _LAB_THRESHOLDS.get(canonical)
        low_threshold = _LOW_THRESHOLDS.get(canonical)
        is_high = (value is not None and high_threshold is not None
                   and value > high_threshold)
        is_low = (value is not None and low_threshold is not None
                  and value < low_threshold)

        # Threshold-derived and qualitative results are more specific than a bare
        # "abnormal" marker, so they outrank it when a lab is measured twice.
        if positive_text:
            kind, rank = f"positive_{canonical}", 3
        elif is_high:
            kind, rank = f"high_{canonical}", 2
        elif is_low:
            kind, rank = f"low_{canonical}", 2
        elif lab.is_abnormal:
            kind, rank = f"abnormal_{canonical}", 1
        else:
            # Nothing indicates abnormality, so record it as an explicit normal:
            # a decoy needs a cited normal value to be refuted with.
            kind, rank = f"normal_{canonical}", 0

        # A repeated analyte gets exactly one flag, and it must be the worst
        # reading: haemoglobin falling 148 -> 120 -> 106 means anaemia, so
        # keeping the earliest (normal) draw would hide the trend that makes the
        # case. Equal ranks resolve to the latest draw.
        previous = seen.get(canonical)
        if previous is not None and previous[1] > rank:
            continue
        if previous is not None:
            features.remove_flag(previous[0])
        features.add_flag(kind, True, citation)
        seen[canonical] = (kind, rank)


def _is_positive_text(value: str) -> bool:
    text = (value or "").strip().lower()
    if not text:
        return False
    if any(word in text for word in _NORMAL_WORDS) and "abnormal" not in text:
        return False
    if text in {"positive", "pos", "+", "++", "+++", "++++", "present", "detected",
                "виявлено", "обнаружено", "є", "есть"}:
        return True
    if re.fullmatch(r"\++", text):
        return True
    if any(word in text for word in ("positive", "present", "detected", "trace",
                                     "++", "виявлено", "обнаружено")):
        return True
    return False


def _is_normal_text(value: str) -> bool:
    text = (value or "").strip().lower()
    return any(word in text for word in _NORMAL_WORDS)


# ----------------------------- medications ----------------------------- #
def _extract_medications(payload: CasePayload, features: ClinicalFeatures) -> None:
    if not payload.prescriptions:
        return

    for item in payload.prescriptions:
        haystack = " ".join(
            part for part in (item.drug, item.dose, item.note, item.route, item.prescriber)
            if part
        ).lower()
        if not haystack.strip():
            continue
        # The pipe-delimited CSV row is unreadable inside a sentence, and the
        # timestamp belongs to the citation frame, not the body.
        citation = _cite(item.summary(), "pharmacy_prescriptions.csv")
        features.evidence.setdefault("medications", [])
        if citation not in features.evidence["medications"]:
            features.evidence["medications"].append(citation)

        for med, keywords in MED_KEYWORDS.items():
            if any(keyword in haystack for keyword in keywords):
                features.add_flag(f"med_{med}", True, citation)
                features.texts[f"med_{med}_drug"] = item.drug or item.note
                if item.timestamp:
                    features.texts.setdefault(f"med_{med}_time", item.timestamp)
                    features.texts.setdefault(f"med_{med}_evidence", citation)

    # Interaction-shaped flags: the actual anti-bias work of step 2.
    if features.has("med_statin") and features.any_of(
        "med_macrolide", "med_azole", "med_fibrate"
    ):
        perpetrator = next(
            (
                key for key in ("med_macrolide", "med_azole", "med_fibrate")
                if features.has(key)
            ),
            "",
        )
        statin_drug = features.texts.get("med_statin_drug", "a statin")
        partner_drug = features.texts.get(f"{perpetrator}_drug", "a CYP3A4 inhibitor")
        features.add_flag(
            "drug_interaction_cyp3a4",
            True,
            f"{statin_drug} combined with {partner_drug} — "
            "CYP3A4 inhibition raises statin exposure [pharmacy_prescriptions.csv]",
        )

    if features.has("med_lithium") and features.has("med_nsaid"):
        lithium_time = features.texts.get("med_lithium_time", "")
        nsaid_time = features.texts.get("med_nsaid_time", "")
        lithium_drug = features.texts.get("med_lithium_drug", "lithium")
        nsaid_drug = features.texts.get("med_nsaid_drug", "an NSAID")
        dates = ", ".join(
            value for value in (lithium_time, nsaid_time) if value
        )
        details = f" ({dates})" if dates else ""
        features.add_flag(
            "drug_interaction_lithium_nsaid",
            True,
            f"{lithium_drug} and {nsaid_drug} are recorded in the medication history"
            f"{details} [pharmacy_prescriptions.csv]",
        )

    if features.has("med_ssri") and features.has("med_linezolid"):
        ssri_time = features.texts.get("med_ssri_time", "")
        linezolid_time = features.texts.get("med_linezolid_time", "")
        ssri_drug = features.texts.get("med_ssri_drug", "an SSRI")
        linezolid_drug = features.texts.get("med_linezolid_drug", "linezolid")
        dates = ", ".join(value for value in (ssri_time, linezolid_time) if value)
        details = f" ({dates})" if dates else ""
        features.add_flag(
            "drug_interaction_serotonergic",
            True,
            f"{ssri_drug} and {linezolid_drug} are recorded in the medication history"
            f"{details} [pharmacy_prescriptions.csv]",
        )


# ------------------------------- notes --------------------------------- #
def _extract_notes(payload: CasePayload, features: ClinicalFeatures) -> None:
    sources: List[Tuple[str, str]] = []
    if payload.doctor_notes:
        sources.append((payload.doctor_notes, "doctor_notes.txt"))
    for note in payload.correlator_notes:
        sources.append((note, "correlator"))

    for text, file_name in sources:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            lowered = stripped.lower()
            for symptom, keywords in SYMPTOM_KEYWORDS.items():
                matched = next(
                    (keyword for keyword in keywords if keyword in lowered), None
                )
                if matched is None:
                    continue
                timestamp = _guess_timestamp(stripped)
                # Quote only the clause that carries the finding: the shared team
                # fixtures keep the whole note in one paragraph, and citing that
                # paragraph once per symptom would repeat it down the whole chain.
                description = clause_for(stripped, matched)
                citation = _cite(
                    description + (f" ({timestamp})" if timestamp else ""), file_name
                )
                if _is_negated(stripped, matched):
                    features.add_flag(f"denies_{symptom}", True, citation)
                else:
                    features.add_flag(f"symptom_{symptom}", True, citation)
                if timestamp:
                    features.texts.setdefault(f"symptom_{symptom}_time", timestamp)
                features.texts.setdefault(f"symptom_{symptom}_evidence", citation)

    if payload.complaints:
        features.evidence.setdefault("chief_complaint", [])
        for complaint in payload.complaints[:4]:
            features.evidence["chief_complaint"].append(
                _cite(complaint[:220], "doctor_notes.txt")
            )


_TIME_RE = re.compile(
    r"(?:Day\s*\d+[,\s]*)?(\d{1,2}[:.]\d{2})|"
    r"((?:Day|День|Доба)\s*\d+)",
    re.IGNORECASE,
)


def _guess_timestamp(line: str) -> str:
    """The event time of a note line, in whatever style the file uses."""
    stamp = note_stamp(line)
    if stamp:
        return stamp
    match = _TIME_RE.search(line)
    if not match:
        return ""
    return (match.group(0) or "").strip(" ,")


def describe_features(features: ClinicalFeatures, limit: int = 80) -> str:
    """Human-readable dump used by the CLI's ``--debug-features`` flag."""
    lines: List[str] = []
    for name in features.active()[:limit]:
        citations = features.evidence.get(name) or []
        suffix = f"  <- {citations[0]}" if citations else ""
        lines.append(f"{name}{suffix}")
    return "\n".join(lines) if lines else "(no features detected)"
