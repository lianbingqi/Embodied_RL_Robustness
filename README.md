# Beyond Aggregate Robustness: Failure Geometry and Hidden Dependencies in Embodied Reinforcement Learning

**University of Maryland, College Park — MSML642 Robotics Final Project**  
**Authors:** Bingqi Lian and Yiwei Jin  
**Instructor:** Jerry Wu

**Research type:** empirical analysis of deployment-shift robustness in trained embodied reinforcement-learning policies

This repository contains the original, lightly cleaned **Google Colab / Jupyter notebooks** and saved experiment artifacts supporting the final report. The RL learning algorithms are established implementations (PPO for MiniGrid FourRooms, SAC with hindsight experience replay for MuJoCo FetchReach). The project work focuses on controlled deployment interventions, trajectory measurements, configuration-level robustness, and statistical analysis.

The final report addresses three questions:

- **RQ1 — Failure geometry:** how does trajectory efficiency change relative to task success under different deployment shifts?
- **RQ2 — Structural dependency:** can policies with identical severity-averaged success curves be vulnerable to different doorway relocations?
- **RQ3 — Behavioral signatures:** which trapping and looping signatures accompany deployment shifts, and how well do these signatures distinguish their sources?

**Current status:** This repository includes the final V2.2 report and *recorded* results from the frozen experiments. A clean-environment, end-to-end rerun of the entire training and evaluation pipeline **has not been independently verified**. Saved artifacts and the verification helper allow a faster check of the reported quantitative findings without retraining. They do **not** substitute for a full independent reproduction.

## 1. Directory layout

```text
.
├── README.md
├── requirements.txt
├── notebooks/                   # 21 original Colab notebooks (.ipynb)
├── configs/                     # 16 experimental configuration JSONs
├── models/                      # FourRooms PPO checkpoints (including 5 formal policies)
├── results/                     # FourRooms raw, summary and diagnostic CSVs
├── figures/                     # FourRooms figures generated during experiments
├── step11_fetchreach/
│   ├── models/                  # 5 final SAC+HER checkpoints plus training-stage saves
│   ├── results/                 # FetchReach evaluation episodes, summaries and tables
│   ├── figures/                 # FetchReach plots
│   └── metadata/                # Saved physics config / environment versions
├── step13_final_freeze/
│   ├── results/                 # Frozen claim, boundary and sensitivity audits
│   ├── figures/                 # Final frozen figures
│   └── metadata/                # Frozen artifact and reproduction manifests
├── phase2_video_demo/           # Comparison clips and example demonstration videos
├── scripts/                     # Lightweight checks on saved artifacts
└── docs/                        # Run order, final report, file-integrity manifest
```

The separately retained full project archive includes exploratory outputs and intermediate experiment records that are not required for inspecting the frozen results. The original archive should be retained for provenance.

## 2. Fastest way to check the main reported results (no RL training)

The stored CSVs and checkpoints are already included in this repository package. On a machine with Python and `pandas` installed, run from the repository root:

```bash
python -m pip install pandas
python scripts/verify_frozen_results.py
```

The script verifies, from stored CSVs, the principal numeric summaries used in the report: FourRooms Dynamics at `p=0.30`, the identical aggregate structural curves alongside distinct critical door sets, mean LOPO balanced accuracy, FetchReach sensor-noise performance at `sigma=0.10 m`, and the actuator-gain `0.10` check. It does **not** train models or re-execute environment rollouts.

For a fuller re-analysis, copy this repository's contents into the Google Drive project folder shown below, then execute these notebooks in Colab, in this order **using the existing frozen CSVs**:

1. `notebooks/Step10_Failure_Geometry_Behavioral_Signatures.ipynb`
2. `notebooks/Step10_1_Mechanism_Refinement.ipynb`
3. `notebooks/Step10_2_Robustness_Checks.ipynb`
4. `notebooks/Step11B_FetchReach_Formal_Analysis.ipynb` (reads existing original and extended FetchReach episodes)
5. `notebooks/Step13_Final_Statistical_Audit_and_Freeze.ipynb` (reads the saved Step 12 actuator-gain results)

These are **analysis notebooks**, not a guarantee of byte-identical regeneration of every plot or bootstrap summary on an untested runtime. Running them may overwrite existing output files; make a copy of the project folder first. Step 10 requires Step 9B input tables already supplied here. Step 11B requires the Step 11A-v2 and v2E CSVs supplied under `step11_fetchreach/results/`. Step 13 requires Step 10, 11B and 12 output tables.

## 3. Colab / Google Drive setup

The notebooks were authored for **Google Colab** and contain imports such as `from google.colab import drive` and path assignments fixed to the following directory:

```python
from pathlib import Path
PROJECT_ROOT = Path('/content/drive/MyDrive/Embodied_RL_Robustness')
```

To execute them **without changing those path assignments**:

1. Download/unzip this GitHub package, preserving folder names.
2. In your **own** Google Drive `MyDrive`, create `Embodied_RL_Robustness`.
3. Upload/copy the package **contents** into that folder, so e.g. `MyDrive/Embodied_RL_Robustness/results/step9b_seed_level_summary.csv` exists. Do not accidentally nest an extra `Embodied_RL_Robustness/Embodied_RL_Robustness` directory.
4. In Colab, open the desired `.ipynb` from `notebooks/`, mount Drive when prompted, and execute cells in order. The notebook's location in `notebooks/` is immaterial to the absolute Drive paths in its code.
5. Follow the pip-install cell at the top of the notebook. If a different Gymnasium or MuJoCo version was already imported, restart the runtime after installation.

**Software:** the recorded FourRooms run used Python 3.13.16, Gymnasium 1.4.0, MiniGrid 3.2.0, Stable-Baselines3 2.9.2 and Torch 2.14.1+cu130. The FetchReach run additionally used Gymnasium-Robotics 1.4.2 and MuJoCo 3.3.0. See `results/step9_versions.json` and `step11_fetchreach/metadata/*system_info*.json` for the saved versions. `requirements.txt` is a convenience reference, **not a validated cross-platform environment lockfile**. GPU availability and exact Colab package versions may change.

### Model checkpoints

The five **formal FourRooms PPO** checkpoints are:

```text
models/ppo_fourrooms13_formal_seed42.zip
models/ppo_fourrooms13_formal_seed123.zip
models/ppo_fourrooms13_formal_seed2024.zip
models/ppo_fourrooms13_formal_seed2025.zip
models/ppo_fourrooms13_formal_seed2026.zip
```

The five **FetchReach SAC+HER final** checkpoints are:

```text
step11_fetchreach/models/seed_<SEED>/sac_her_fetchreach_seed<SEED>_final.zip
```

with `<SEED>` one of `42`, `123`, `2024`, `2025`, `2026`. These model ZIP files are checkpoint formats used by Stable-Baselines3, not source-code archives. Do not unzip them manually for loading. The checkpoints present in the repository must be placed at the same Drive-relative paths for the notebooks to load them.

### Special case: the separate Step 11A worker folder

`notebooks/Step11A_v2_FetchReach_Physics_Worker.ipynb` originally saves training outputs to:

```text
/content/drive/MyDrive/Embodied_RL_Robustness_Step11_Reach/
```

The next notebook, `notebooks/Step11A_v2E_FetchReach_Severity_Extension_MIGRATED.ipynb`, begins with a **one-time migration** cell that copies the separate worker folder into `MyDrive/Embodied_RL_Robustness/step11_fetchreach/` and **deletes the old worker directory after verifying sizes**. The repository already contains the resulting *migrated* `step11_fetchreach/` assets. Do **not** rerun this migration against an original worker folder unless you have backed it up and intend to move it. If the worker directory is absent, the cell prints `Nothing to migrate` and continues, using the existing migrated artifacts.

Step 11A-v2 selected 50 fixed evaluation seeds whose initial end-effector-to-goal distances were **at least 0.075 m**. The first 30 of those seeds were also used for nominal QC, so the reported nominal evaluation is **not an independent holdout benchmark**. The seed table is `step11_fetchreach/results/step11A_v2_fixed_evaluation_seeds.csv`. The same evaluation seeds were used across conditions to make matched comparisons.

## 4. Full experiment notebook run order

The workflow developed through exploratory phases and then a frozen formal phase. **To reproduce the final paper, start at the formal stage; early MVP notebooks are historical pilots.** See [`docs/NOTEBOOK_RUN_ORDER.md`](docs/NOTEBOOK_RUN_ORDER.md) for inputs, outputs, and dependencies.

**Formal FourRooms (the source of RQ1–RQ3):**

1. `Step9_Formal_FourRooms_MultiSeed.ipynb` — train five FourRooms PPO policies and perform the original Dynamics / Observability / Structural study. **Important:** Step 9 uses an earlier *paired-displacement* structural protocol.
2. `Step9B_Refinement_Evaluation_Only.ipynb` — reuse frozen policies, add low-severity Dynamics, and run the **final v1.1 four-door subset relocation protocol** (16 combinations). **The manuscript's RQ2 structural results come from Step 9B**, not Step 9's preliminary structural schedule.
3. `Step10_Failure_Geometry_Behavioral_Signatures.ipynb` — compute failure geometry, structural sensitivity matrices, combinatorial comparison, behavioral dataset and LOPO classifier.
4. `Step10_1_Mechanism_Refinement.ipynb` — route-family identification and blocked-vs-looping failure subtypes.
5. `Step10_2_Robustness_Checks.ipynb` — threshold checks, bootstrap comparisons and classifier feature ablations.

**Physics-based complementary study (chiefly outcome–efficiency separation, not independent RQ2 validation):**

6. `Step11A_v2_FetchReach_Physics_Worker.ipynb` — SAC+HER training, 50 matched evaluation seeds, nominal QC, initial sensor / actuation noise ranges. Originally writes a separate Drive folder (see above).
7. `Step11A_v2E_FetchReach_Severity_Extension_MIGRATED.ipynb` — one-time migration when needed, evaluate expanded noise severities with the same five frozen SAC+HER policies.
8. `Step11B_FetchReach_Formal_Analysis.ipynb` — merge initial and extended episodes and compute the physics summaries and figures.
9. `Step12_FetchReach_Actuator_Gain_Control.ipynb` — evaluate deterministic actuator-gain reduction using five saved SAC+HER policies and the matched seed table.
10. `Step13_Final_Statistical_Audit_and_Freeze.ipynb` — final threshold checks, cluster bootstrap, metric sensitivity and frozen claim/figure manifests.

**Optional video:** `Phase2_Video_Demo_Generator_HEADLESS_FIXED.ipynb`, which uses the stored models and results to make the demo clips. The already recorded clips are under `phase2_video_demo/`.

**Historical MVP / pilots:** `MVP_Embodied_RL_Robustness_Step1.ipynb`, `MVP_Embodied_RL_Robustness_Step2_Dynamics.ipynb`, `MVP_Embodied_RL_Robustness_Step2B_Extended_Dynamics.ipynb`, `MVP_Embodied_RL_Robustness_Step3_Observability.ipynb`, `MVP_Embodied_RL_Robustness_Step4_Spatial.ipynb`, `MVP_Embodied_RL_Robustness_Step5_FiveSeed_Main.ipynb`, `Step6R_Fast_FourRooms13_Cached_Shaping.ipynb`, `Step6S_FourRooms_RouteDiagnostic_PairedShift.ipynb`, `Step7_DomainRandomization_Mitigation_Pilot.ipynb` and `Step8_MVP_Consolidation.ipynb`. They document earlier exploration, and **are not mandatory** for regenerating the manuscript's final frozen analysis.

## 5. Mapping the final report to exact saved artifacts

| Report component | Primary notebook(s) | Saved evidence |
|---|---|---|
| **RQ1: FourRooms failure geometry** | Step 9B → Step 10 → Step 13 | `results/step9b_across_seed_bootstrap_summary.csv`, `results/step10_success_efficiency_boundaries.csv`, `results/step10_failure_geometry_summary.csv` |
| **RQ2: identical aggregate curves, distinct dependencies** | Step 9B → Step 10 → Step 10.1 | `results/step9b_structural_v11_episodes.csv`, `results/step10_single_door_success_matrix.csv`, `results/step10_structural_combinatorial_prediction.csv`, `results/step10_1_policy_route_families_fixed.csv` |
| **RQ3: failure signatures and LOPO** | Step 10 → Step 10.1 → Step 10.2 | `results/step10_behavioral_signature_dataset.csv`, `results/step10_lopo_degraded_conditions_fold_metrics.csv`, `results/step10_lopo_degraded_conditions_predictions.csv`, `results/step10_1_confusion_by_mechanism.csv` |
| **FetchReach sensing / actuation** | Step 11A-v2 → Step 11A-v2E → Step 11B | `step11_fetchreach/results/step11B_fetchreach_merged_summary.csv`, `step11_fetchreach/results/step11B_fetchreach_normalized_policy_curves.csv`, `step11_fetchreach/results/step11B_fetchreach_merged_episodes.csv` |
| **FetchReach actuator gain** | Step 12 → Step 13 | `step11_fetchreach/results/step12_fetchreach_actuator_gain_aggregate.csv`, `step11_fetchreach/results/step12_fetchreach_actuator_gain_normalized.csv`, `step13_final_freeze/results/step13_actuator_gain_metric_divergence.csv` |
| **Final audit and frozen claims** | Step 13 | `step13_final_freeze/results/step13_final_claim_audit.csv`, `step13_final_freeze/results/step13_final_frozen_findings.json`, `step13_final_freeze/metadata/step13_artifact_hash_manifest.csv` |

Representative frozen plots are under `figures/`, `step11_fetchreach/figures/` and `step13_final_freeze/figures/`. The original demonstration clips are under `phase2_video_demo/comparison_clips/`. The authoritative report included with this snapshot is [`docs/Final_Report_V2_2.pdf`](docs/Final_Report_V2_2.pdf). Figure 2 contains the shared severity-averaged structural success curve and its post hoc combinatorial reconstruction; Figures 3–4 provide the route-family and per-door evidence.

## 6. Evaluation protocol and interpretation notes

- FourRooms: five independent nominal PPO checkpoints, seeds `42`, `123`, `2024`, `2025`, `2026`. The final structural test consists of **16 configurations per policy**, one deterministic rollout per policy–topology pairing. Across the five policies this yields 80 recorded evaluations.
- Dynamics corruption is stochastic and averaged over multiple episodes; Observability and Structural summaries come from deterministic rollouts. Their summaries are **not identical sampling units**.
- The final structural aggregation groups by the **number** of relocated doorways, while the underlying analysis retains **which doors** moved. The shared five-point aggregate curve is `[1, 0.5, 1/6, 0, 0]` for the particular fixed FourRooms evaluation.
- RQ3 classifies 115 degraded policy–condition summaries using five trajectory-derived features. The reported balanced accuracy and macro-F1 are **averages over five leave-one-policy-out folds**, whereas the confusion matrix pools predictions from all folds.
- Episode truncation (1,352 steps in FourRooms) influences failure length and efficiency measurements. FetchReach uses a separate path-efficiency definition and severity scale, so direct numerical comparison of warning-margin magnitudes across testbeds is not appropriate.
- Final results are **conditional on the evaluated environments, trained policies and tested perturbations**. They should not be interpreted as a general guarantee for new robotic tasks.

## 7. Scope, reproducibility and provenance

This is an artifact repository for the empirical study described in `docs/Final_Report_V2_2.pdf`. The `notebooks/` directory preserves the recorded scientific computations and results, with obsolete end-of-notebook ZIP-packaging cells omitted; the FourRooms and FetchReach final checkpoints and saved evaluation results remain included. Experiment configurations and provenance/figure manifests are retained. See `docs/NOTEBOOK_RUN_ORDER.md` for execution order and important scope limitations.

The `docs/REPOSITORY_FILE_MANIFEST.tsv` file provides SHA-256 checksums for all other files in this snapshot, including the PDF and notebooks. The Step 13 figure manifest preserves historical source paths, some of which point to archived staging folders; the frozen copies of these figures are included under `step13_final_freeze/figures/`. The manifest excludes itself to avoid a circular hash. This snapshot does not establish that a full independent retraining and evaluation run reproduces the results in a fresh environment.

The original complete project archive remains a separate provenance record. Attribution and any required AI-tool disclosures should follow the actual course submission and institutional policies. No personal access tokens, Drive credentials or account-specific secrets are required by the included artifact files.
