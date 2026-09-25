# Project Documentation Index

Smartphone transportation-mode classification (SHL-2026, 8 classes), motorcycle class,
and harsh-driving detection. The plan these docs track is `../Detect_Harsh_Driving.md`.

| Doc | Contents |
|---|---|
| [01_objective_and_strategy](01_objective_and_strategy.md) | Goal, competition context, leak-free LOUO strategy, honest "80%" read |
| [02_environment_and_hosting](02_environment_and_hosting.md) | M4/venv/TF quirks, CPU training rule, SSD/exFAT setup, storage, git policy |
| [03_data_inventory](03_data_inventory.md) | Every dataset: sizes, paths, status, schema at a glance |
| [04_acquisition_log](04_acquisition_log.md) | Chronological acquisition events, verdicts, blocked/dropped sets |
| [05_data_formats_and_parsing](05_data_formats_and_parsing.md) | Exact file formats + parse plans (SHL 2026/legacy, Collecty, GeoLife, TMD, driver) |
| [06_model_architecture](06_model_architecture.md) | MSRLSTMNP layout, shape couplings, config values, param counts |
| [07_training_pipeline](07_training_pipeline.md) | LOUO flags, normalization, augmentation, commands, seed queue |
| [08_experiments](08_experiments.md) | Full run registry with real metrics (R1/R2/R3, ablations, cross-dataset) |
| [09_eval_methodology](09_eval_methodology.md) | Eval panels, metrics, leak rules, GPS-branch decision, test-time adaptation |
| [10_behavior_branch](10_behavior_branch.md) | Harsh-driving event layer + driverBehaviorDataset ground truth |
| [11_status_and_roadmap](11_status_and_roadmap.md) | Live status, running jobs, ordered next steps, open questions |

Git: tracked at `github.com/udaykamboj/sigma` (private). Data/model weights/venv are
gitignored (see §6 of `02_environment_and_hosting.md`).