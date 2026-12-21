# Running the experiments

Start with standard CSV observations and a JSON dataset manifest, as described in [data format](data_format.md). The code includes CGM preprocessing, feature computation, event detection, matching and aggregation. NHS raw-format conversion, reference assembly and date alignment precede the standard input interface.

## Environment

Install the pinned direct dependencies from `requirements.txt`. The tested environment uses Python 3.12.7, NumPy 1.26.4, pandas 2.2.3, SciPy 1.14.1, FilterPy 1.4.5, matplotlib 3.9.2 and Plotly 5.24.1.

Run the commands from the repository root.

## Synthetic example

```bash
python examples/synthetic_demo.py --out-dir examples/generated/demo
python reproduce.py --manifest examples/generated/demo/manifest.json --validate-inputs
python reproduce.py --manifest examples/generated/demo/manifest.json --methods all --smoke --out-dir results/smoke_synthetic
```

The synthetic example exercises the input interface, preprocessing, all eight configurations and output generation with illustrative inputs. A single-participant standard deviation is undefined and may appear as a blank cell.

## NHS experiments

The NHS inpatient dataset may be made available upon reasonable request to Hood Thabit, as described in the manuscript. The experiments require the external prepared dataset bundle including the historical calibration candidate values. Place the bundle at `datasets/nhs_v1/` or use its manifest at another accessible path.

```bash
python reproduce.py --manifest datasets/nhs_v1/manifest.json --validate-inputs
python reproduce.py --manifest datasets/nhs_v1/manifest.json --plan
python reproduce.py --manifest datasets/nhs_v1/manifest.json --records nhs_01_fiasp --methods all --smoke --out-dir results/smoke_nhs
python reproduce.py --manifest datasets/nhs_v1/manifest.json --methods all --out-dir results/nhs_run
```

The input validation command checks data and declared checksums. The plan lists selected records, methods and calibration mode. Both commands run without detection. The `--smoke` option is limited to two selected records. Without `--records`, all records in the manifest are selected.

The eight available configurations are `baseline`, `fusion`, `signal_only`, `physiology_only`, `dexcom`, `equal_weights`, `signal_leaning` and `physiology_leaning`. Use `--methods` to select any subset. Use `--threshold-file` to apply previously fitted calibration and `--no-figures` to skip plots. Select a new output directory for each run.

Full-fusion features are computed once per record and reused. The settings are stored in `configs/primary.json` and `configs/sensitivity.json`. The shared calibration is the unrounded full-fusion Q75. The NHS analysis uses the complete historical calibration pool even when execution is restricted to a subset. Automatic calibration for other datasets is specified in [data format](data_format.md).

## Output and evaluation

- `scores/<record_id>/` — prepared observations, physiological estimates, component features and full-fusion score.
- `calibration/` — threshold metadata and candidate exports for automatic calibration.
- `events/<method>/<record_id>.csv` — detected intake events.
- `evaluation/` — session and participant metrics, manuscript tables and onset summaries for labeled inputs.
- `figures/` — three-panel example when baseline and fusion are both selected. Participant 16/aspart is used when available.
- `run_manifest.json` — execution scope, inputs, configuration hashes, calibration and environment.

Reference events are used for evaluation and annotated figures. Matching assigns eligible detection–reference pairs in ascending absolute time difference with an inclusive ±45-minute window. Counts are pooled across sessions within each participant and summarized using participant-level means and sample standard deviations. The manifest supplies the observation duration used for FP/day.

## Verification

```bash
python reproduce.py --check-layout
python -m unittest discover -s tests -p 'test_*.py'
```

The source integrity check verifies source hashes and the NHS cohort definition. The regression tests cover input validation, scoring and fallback, missing-data masking, prominence calibration and event matching. For verification of the NHS experiments against the manuscript, see [validation](validation.md) and [manuscript-to-code mapping](paper_result_mapping.md). The independent clinician-adjudicated free-living analysis is described in [clinician evaluation scope](clinician_evaluation_scope.md).
