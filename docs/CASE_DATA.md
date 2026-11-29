# Case data and scenarios

The built-in cases use synthetic clinical data. Each case directory can contain
the following source files:

- `vitals.csv`
- `lab_results.json`
- `pharmacy_prescriptions.csv`
- `doctor_notes.txt`

The application may read these source files. Evaluation materials are separate:

- `eval/truth/case_N.json` contains the answer key and rubric. Never load it in
  the application or send it to a model as input.
- `eval/prompts/case_N.txt` contains a plain-text version of the case for
  one-shot evaluation.

## Data formats

- `vitals.csv` stores timestamps and observations such as pulse, blood pressure,
  temperature, oxygen saturation, and respiratory rate. Blank cells represent
  missing values; the loader accepts common header variations.
- `pharmacy_prescriptions.csv` stores medication events. Supported layouts
  include `timestamp,drug,dose,route,prescriber,source,action,note` and
  `timestamp,medication,dosage,unit,notes`.
- `lab_results.json` accepts both a `results` array (with fields such as
  `timestamp`, `test`, `value`, `unit`, `ref_range`, and `flag`) and grouped
  `blood`/`urine` panels with a `collected_at` timestamp.
- `doctor_notes.txt` can use timestamped plain-text entries or headings such as
  `=== YYYY-MM-DD HH:MM | source ===`.
- `case_01` is an alternate encoding of the atropine case and uses relative
  timestamps such as `Day 1, 14:00`.

In Case 1, the heart rate rises gradually from 72 to 132 bpm over approximately
19 hours. Describe this as a progressive rise, not a sudden spike.

## Built-in scenarios

| Case | Hidden cause | Obvious alternatives to challenge |
| --- | --- | --- |
| `case_1` | Systemic anticholinergic toxicity after atropine 1% eye drops | Viral illness, supraventricular tachycardia, anxiety, pulmonary embolism |
| `case_2` | Chronic lead exposure from old paint during renovation | Hypertension, iron deficiency, thalassaemia, sleep apnoea |
| `case_3` | Simvastatin and clarithromycin interaction causing rhabdomyolysis and acute kidney injury | Influenza, urinary infection, dehydration, exercise |
| `case_4` | Carbon monoxide poisoning from a faulty gas-boiler exhaust flue | Viral illness, migraine, primary arrhythmia; a normal standard pulse-oximeter reading is misleading |
| `case_5` | Acute-on-chronic lithium toxicity after volume depletion and NSAID use | Dehydration alone, stroke, gastrointestinal infection |
| `case_6` | Serotonin syndrome after linezolid is added to long-term sertraline | Sepsis, neuroleptic malignant syndrome, primary arrhythmia |

All six cases are synthetic. Cases 4-6 were added for demo and regression
testing; they are not clinical guidance. The offline engine should identify
their distinct causes from the case evidence, including when no LLM is
configured.

## Regenerating demo cases

The generator creates only missing case folders by default. To create one case
explicitly:

```powershell
python -m tools.generate_demo_cases --only case_4
```

`--force` requires `--only` and overwrites just that selected folder. Do not
force-regenerate a curated case unless you intend to replace its data.
