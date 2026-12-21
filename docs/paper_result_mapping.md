# Manuscript-to-code mapping

The NHS experiments described in the manuscript can be run with the [standard manifest interface](reproduction.md). Output paths below are relative to the selected run directory.

| Manuscript item | Implementation or output |
| --- | --- |
| Figure 1 | Conceptual overview of the detection framework |
| Table I | Glucose trend definitions in `fusion_based.py` |
| Table II | Primary method definitions in `configs/primary.json` and `run_experiments.py` |
| Table III | `evaluation/table_iii.csv` |
| Table IV | `evaluation/table_iv.csv`; sensitivity settings in `configs/sensitivity.json` |
| Table V | Separate clinician-adjudicated free-living evaluation; see [scope](clinician_evaluation_scope.md) |
| Figure 2 | `figures/example_nhs_16_aspart.png` |
| Figure 3 | `evaluation/primary/onset/` |
| Table VI | `evaluation/table_vi.csv` |

The Figure 2 example defaults to participant 16/aspart when available. Plot formatting and resolution can be adapted for presentation. The numerical checks for the NHS analyses are described in [verification](validation.md).
