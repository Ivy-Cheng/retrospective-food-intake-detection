# Dataset inputs

This repository accepts CGM observations, optional bolus insulin records, and optional reference intake times in standard CSV files with a JSON manifest. See [data format](../docs/data_format.md) for the required schema. The workflow includes signal preprocessing.

## NHS inpatient dataset

The prepared NHS input bundle comprises 31 sessions from 16 participants, including date-shifted observations, prepared reference events and the historical candidate prominence values used for calibration. The bundle is external to this repository. As stated in the manuscript, the NHS inpatient dataset may be made available upon reasonable request to Hood Thabit. Users with authorized access should arrange the required inputs as described in [data format](../docs/data_format.md) and place the manifest at `nhs_v1/manifest.json`.

## Other data

The T1D-UOM dataset described in the manuscript is publicly available at [Zenodo](https://doi.org/10.5281/zenodo.15806142). The separate clinician-adjudicated reference annotations are external to this repository. See [clinician evaluation scope](../docs/clinician_evaluation_scope.md).

For other datasets, prepare the CSV inputs and manifest using the same input contract. The [synthetic example](../examples/synthetic_demo.py) generates an executable demonstration dataset.

Dataset contents are excluded from Git. Follow the applicable data access and sharing arrangements.
