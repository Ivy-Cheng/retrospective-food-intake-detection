# Verification and reproducibility

The repository implements the NHS inpatient primary, ablation and sensitivity experiments described in the associated manuscript. Verification used the prepared external NHS cohort of 16 participants and 31 sessions.

## Execution checks

The pinned direct dependencies in requirements.txt were tested using Python 3.12.7. Dependency consistency checking reported no broken requirements.

| Check | Result |
| --- | --- |
| Source integrity and cohort definition | 24 source modules; 16 participants and 31 sessions |
| Regression tests | 29 tests passed |
| Synthetic input and workflow | One synthetic record, all eight configurations |
| NHS input validation | All 31 sessions |
| NHS single-session workflow check | One NHS record, all eight configurations |
| Full NHS experiment | All 31 sessions, all eight configurations |
| Input integrity | Declared input hashes unchanged during execution |

The NHS experiment used all 594 finite values from the full-fusion calibration candidate exports, yielding an unrounded shared 75th-percentile prominence threshold of 0.2817893997049994. The single-session workflow check used the same complete calibration pool.

## Comparison with the manuscript

The outputs from the complete NHS experiment were compared with the manuscript's reported results at the printed precision. Sensitivity and FP/day use participant-level mean and sample standard deviation.

| Manuscript results | Comparison |
| --- | --- |
| Table III – primary and ablation analyses | 16/16 numerical entries matched |
| Table IV – trend and weighting sensitivity analyses | 20/20 numerical entries matched |
| Table VI – participant-level results | All 64 rows and 640 numerical entries matched |
| Reported overall improvement | 19.7-percentage-point increase in sensitivity; 50.0% reduction in FP/day |
| Fusion onset timing | 92 matched detections; 19.6% earlier, 12.0% exact and 68.5% later |

The representative example (16/aspart) and onset-distribution plots were generated successfully. The example yielded two baseline and three fusion detections. Matched-event counts for the onset analysis were 71 (baseline), 92 (fusion), 78 (signal-only) and 47 (physiology-only).

## Access and scope

The synthetic example can be run without clinical inputs. The full NHS experiments require authorized access to the prepared external observations, reference events and calibration candidate exports. See [dataset inputs](../datasets/README.md) and [running the experiments](reproduction.md).

The free-living clinician-adjudicated evaluation and its reference annotations are outside this NHS workflow. See [clinician evaluation scope](clinician_evaluation_scope.md).

The experiment runner writes its execution status and input provenance to run_manifest.json. Comparison against the manuscript is a separate verification step. The generated tables and plots are available in each run's output directory.
