# Dr. House - cases 1-3 (hand-written, v1)

## Layout
- `data/case_N/` : the 4 files the system may read (`vitals.csv`, `lab_results.json`, `pharmacy_prescriptions.csv`, `doctor_notes.txt`).
- `eval/truth/case_N.json` : answer key + rubric. **Never** read this from the app or send it to a model as input.
- `eval/prompts/case_N.txt` : the same case as a judge might paste it (free text, one-shot).

## Schema notes for teammates
- `vitals.csv` columns unchanged. Timestamps are ISO. Blank cells = missing.
- `pharmacy_prescriptions.csv` columns unchanged (`timestamp,medication,dosage,unit,notes`).
- `lab_results.json` is now `{"results": [{timestamp, test, value, unit, ref_range, flag}, ...]}` (was one flat object). `value` can be a number or a string.
- `doctor_notes.txt` is a sequence of entries headed `=== YYYY-MM-DD HH:MM | source ===`.
- Case 1 matches `mock_response.json` (patient, 34F; purchase 2026-03-09 14:00; HR 132 at 2026-03-10 09:30; ED exam 2026-03-11 11:15). The HR rise in the data is gradual (72 -> 132 over ~19 h), so the mock's "sudden spike" line should say "progressive rise".

## Cases
1. Acute - atropine 1% eye drops -> systemic anticholinergic toxicity (traps: virus, SVT, anxiety, PE).
2. Chronic / household - lead from old paint during renovation (traps: hypertension, iron deficiency, thalassaemia, sleep apnoea).
3. Noisy interaction - simvastatin + clarithromycin from two prescribers -> rhabdomyolysis + AKI (traps: flu, UTI, dehydration, exercise).
