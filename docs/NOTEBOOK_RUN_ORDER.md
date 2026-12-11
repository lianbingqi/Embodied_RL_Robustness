# Notebook run order and reproducibility boundaries

Each notebook below is included under `notebooks/` with its original filename. **Run cells top-to-bottom in Google Colab**. Notebooks use absolute Google Drive paths under `/content/drive/MyDrive/Embodied_RL_Robustness` unless otherwise noted.

| Stage | Notebook | Required inputs | Main generated output(s) |
|---|---|---|---|
| FourRooms formal | `Step9_Formal_FourRooms_MultiSeed.ipynb` | MiniGrid, PPO training environment | `models/ppo_fourrooms13_formal_seed*.zip`, `results/step9_*` |
| FourRooms final structural | `Step9B_Refinement_Evaluation_Only.ipynb` | Step 9 PPO checkpoints and outcomes | `results/step9b_*`, especially `step9b_structural_v11_episodes.csv` |
| RQ1–RQ3 primary analysis | `Step10_Failure_Geometry_Behavioral_Signatures.ipynb` | Step 9 / Step 9B outputs | `results/step10_*`, `figures/step10_*` |
| Route and subtype refinement | `Step10_1_Mechanism_Refinement.ipynb` | Step 9B / Step 10 outputs | `results/step10_1_*`, `figures/step10_1_*` |
| Robustness checks | `Step10_2_Robustness_Checks.ipynb` | Step 10 / 10.1 outputs | `results/step10_2_*` |
| FetchReach physics training | `Step11A_v2_FetchReach_Physics_Worker.ipynb` | Gymnasium Robotics, SAC+HER | original `MyDrive/Embodied_RL_Robustness_Step11_Reach` folder |
| FetchReach extension + migration | `Step11A_v2E_FetchReach_Severity_Extension_MIGRATED.ipynb` | Step 11A models/episodes, matched evaluation seeds | `step11_fetchreach/results/step11A_v2E_*` |
| Physics analysis | `Step11B_FetchReach_Formal_Analysis.ipynb` | Step 11A + Step 11A-v2E episode tables; Step 10 results | `step11_fetchreach/results/step11B_*` |
| Physics actuator control | `Step12_FetchReach_Actuator_Gain_Control.ipynb` | final SAC+HER models, matched seeds | `step11_fetchreach/results/step12_*` |
| Freeze and final audit | `Step13_Final_Statistical_Audit_and_Freeze.ipynb` | Step 10, 11B, 12 final result tables | `step13_final_freeze/results/step13_*`, figures and manifests |

**Important Step 9 vs Step 9B distinction:** Step 9 originally used a symmetric paired-door displacement schedule. Step 9B changed the formal structural protocol to independently relocated subsets of four specific doors. Therefore the final paper's structural success curves and dependency map are tied to **Step 9B v1.1**.

**Important Step 11 migration warning:** Step 11A-v2E contains a one-time migration cell that may **delete the old Step 11A worker folder after a successful size-check migration**. The public repository already contains the migrated assets. Back up the original worker folder before rerunning the migration stage.

**From frozen data:** The repository contains source CSVs for Steps 10, 10.1, 10.2, 11B, 12 and 13. On a copied Colab Drive folder, their analysis can be rerun without training new policies, though regeneration may replace saved outputs. The `scripts/verify_frozen_results.py` helper performs an even lighter *static stored-result verification*.

**From initial training:** Reproducing from scratch also requires rerunning Step 9 and Step 11A-v2. The exact time requirements and results under a fresh runtime have not been validated. Some early pilot results are not used in the manuscript.

**Early exploration:** `MVP_Embodied_RL_Robustness_Step1.ipynb`, `MVP_Embodied_RL_Robustness_Step2_Dynamics.ipynb`, `MVP_Embodied_RL_Robustness_Step2B_Extended_Dynamics.ipynb`, `MVP_Embodied_RL_Robustness_Step3_Observability.ipynb`, `MVP_Embodied_RL_Robustness_Step4_Spatial.ipynb`, `MVP_Embodied_RL_Robustness_Step5_FiveSeed_Main.ipynb`, `Step6R_Fast_FourRooms13_Cached_Shaping.ipynb`, `Step6S_FourRooms_RouteDiagnostic_PairedShift.ipynb`, `Step7_DomainRandomization_Mitigation_Pilot.ipynb`, `Step8_MVP_Consolidation.ipynb`. `Phase2_Video_Demo_Generator_HEADLESS_FIXED.ipynb` is an optional demo regeneration stage.

**Artifact packaging:** Optional, obsolete end-of-notebook ZIP-packaging cells were removed in the GitHub distribution. This does not remove training, evaluation, analysis, plotting or the stored result tables. In Steps 11A-v2E and 12, configuration and runtime-metadata writes originally located in a packaging cell were retained as dedicated final cells. The separate original project archive preserves the historical notebook versions.
