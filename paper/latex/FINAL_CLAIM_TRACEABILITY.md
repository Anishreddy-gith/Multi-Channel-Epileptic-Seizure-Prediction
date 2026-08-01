# Final Claim-to-Artifact Map

| Paper claim | Repository artifact(s) |
| --- | --- |
| Dataset size: 10 patients, 273 EDFs, 50 seizures, 734,796 windows; 14,145 positive and 720,651 negative windows | `outputs/paper/data_audit_report.json`; `outputs/paper/label_audit/label_audit_summary.json`; `paper/tables/dataset_summary.csv` |
| Patient-disjoint split and split membership | `data/processed/splits/train_metadata.csv`; `data/processed/splits/validation_metadata.csv`; `data/processed/splits/test_metadata.csv`; `paper/tables/patient_split_table.csv`; `outputs/paper/data_audit_report.json` |
| Shard integrity and absence of detected patient/index/content duplicates across splits | `outputs/paper/data_audit_report.json` |
| Preprocessing settings | `src/data/preprocess_eeg.py`; `paper/tables/dataset_summary.csv` |
| No evidence of mechanical label contamination under implemented checks | `outputs/paper/label_audit/label_audit_summary.json`; `outputs/paper/label_audit/label_quality_examples/` |
| Early-preictal fraction, distance to onset, and overlap correlation | `outputs/paper/label_audit/label_audit_summary.json`; `outputs/paper/label_audit/positive_window_distance_to_seizure.csv`; `outputs/paper/label_audit/neighbor_overlap_segment_correlations_sample.csv` |
| Model parameter counts and completion status | `paper/tables/model_configuration_table.csv`; Step 3 status JSON files under `outputs/paper/overnight_20260628_034710/status/` |
| Final model metrics | Step 3 status and metrics JSON files under `outputs/paper/overnight_20260628_034710/` |
| Imbalance-strategy selection | `experiments/overnight_20260628_034710/configs/frozen_imbalance_strategy.json`; Step 1 status JSON files under `outputs/paper/overnight_20260628_034710/status/` |
| Training configuration | `experiments/overnight_20260628_034710/run_manifest.json`; `paper/tables/training_configuration_table.csv` |
| Horizon-ablation sample counts and metrics | `outputs/paper/preictal_horizon_ablation/preictal_horizon_ablation_summary.json`; `outputs/paper/preictal_horizon_ablation/tables/dataset_statistics_by_horizon.csv`; `outputs/paper/preictal_horizon_ablation/tables/preictal_horizon_model_comparison.csv` |
| Figures used in the final paper | `paper/figures/` (all files are existing generated assets) |

## Scope Notes

- The Hybrid result is an incomplete, time-limited run and is not treated as a completed architecture comparison.
- The audit provides no evidence of mechanical contamination under the implemented checks; it does not prove that every possible source of leakage or label uncertainty is absent.
- Metrics are window-level. Seizure-level sensitivity, false alarms per hour, time in warning, repeated-seed uncertainty, and leave-one-patient-out results are unavailable.
