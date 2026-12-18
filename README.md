# NSCN-DCFA: Generalized Zero-Shot Recognition of Wheelchair-User Activities from Video

This repository contains the code, the extracted features and the trained weights for the paper
*NSCN-DCFA: Generalized Zero-Shot Recognition of Wheelchair-User Activities from Video*.

The framework recognizes the daily activities of wheelchair users in the generalized zero-shot (GZSL)
setting. Two experts share a frozen CLIP ViT-B/32 encoder:

* **Seen-class expert (NSCN-DCFA).** A Node-based Semantic Composition Network composes 24 expert-written
  attribute phrases per class with a graph attention network. Dual Cross-modal Fusion Attention aligns the
  result with the 32 frame features of a clip. Any seen-class classifier can take this role; a linear probe
  is included for comparison.
* **Zero-shot expert (CLIP-Desc).** This expert needs no training. It scores every class against the mean CLIP
  text embedding of four short descriptions.
* **Expert gate.** The gate has no parameters. If the top class of CLIP-Desc over all classes is unseen, that
  class is predicted. Otherwise the seen-class expert chooses among the seen classes.

No video of an unseen class is used for training, calibration or model selection.

Over 15 repeated stratified splits of the four-class wheelchair-user dataset, the gated model reaches
**87.9% HM with one unseen class**. CLIP-Desc reaches 86.0% (difference +1.9 points, 95% CI [+0.9, +2.8]),
and CLIP with class names reaches 79.8%. With two unseen classes, the gated model reaches 86.0% and CLIP-Desc
85.9%.

On UCF-101 (51 seen / 50 unseen classes, 30 splits), the same gate with a linear seen expert raises the HM
from 74.2% (CLIP-Desc) to **77.6%**, and it does so in every split.

## Repository structure

```
pipeline/                      original end-to-end pipeline (reference split)
  gzsl_pipeline.py             phases 0-5: splits, attribute nodes, CLIP features, NSCN, DCFA, evaluation
  sota_comparison.py           calibrated baselines (Direct CLIP, CLIP Ensemble, ESZSL, SAE, ALE)
  gzsl_sota_results.json       output of sota_comparison.py
  gzsl_outputs/
    phase0/                    config.json, splits.json (reference split, seed 42, and the four LOCO trials)
    phase1/                    attribute phrases (semantic_text.json) and their embeddings
    phase2/raw_features/       CLIP ViT-B/32 features of the 213 clips (32 frames x 512 per clip)
    phase3/, phase4/           trained NSCN and DCFA weights for the four trials of the reference split
    phase5/results.json        transductively calibrated NSCN-DCFA on the reference split
experiments/                   expert gate and repeated-split evaluation
  harness.py                   loads the pipeline definitions and saved features; builds the repeated splits
  trainer.py                   NSCN and DCFA training (same architecture and hyper-parameters as the pipeline)
  gate.py                      expert gate (Section 3.9) and its optional pseudo-unseen offset
  final_run.py                 15 splits x 10 folds; saves the score matrices of every model
  final_analysis.py            computes every reported number from the saved score matrices
  final_logits/                saved score matrices of the run reported in the paper
  final_numbers.json           output of final_analysis.py for final_logits/
  repeated_splits.json         train/test clips of the 15 splits (exported from harness.video_split)
  make_figs_results.py         Figures 5, 7 and 8
  make_fig23.py                Figures 2 and 3
  fig6_embed.py                Figure 6
ucf101/
  UCF101_gated_GZSL.ipynb      UCF-101 evaluation (Colab, T4 GPU), with the outputs of the reported run
```

## Installation

The experiments run on a CPU. The reported results were produced with Python 3.14.

```bash
pip install -r requirements.txt
```

The reported results were produced with the following package versions:

| Package | Version |
|---|---|
| Python | 3.14 |
| PyTorch | 2.12 |
| scikit-learn | 1.9 |
| SciPy | 1.17 |
| NumPy | 2.4 |
| sentence-transformers | 5.6 |
| OpenAI CLIP | git |

## Data

The raw videos show identifiable participants and are **not** distributed. The repository includes
everything needed to reproduce the results without them:

* the CLIP features of all 213 clips;
* the split definitions;
* the attribute phrases and class descriptions;
* the trained weights for the reference split.

The class descriptions (`CLIP_DESCRIPTIONS`) and attribute categories are defined in `pipeline/gzsl_pipeline.py`.
The generated phrases are stored in `pipeline/gzsl_outputs/phase1/semantic_text.json`.

To extract features from your own videos, place them in `pipeline/<class>/<name>.mp4`. Use the four class
folders `drinking`, `eating`, `stress_ball_activity` and `writing_reading`. Then run the pipeline from phase 0.

## Reproducing the results

All commands are run from the folder that contains the script.

**1. Recompute every reported number from the saved score matrices.** This takes about a minute.

```bash
cd experiments
python final_analysis.py --out my_numbers.json      # identical to final_numbers.json
```

**2. Re-run the repeated-split experiment.** This takes about one hour on a CPU. Seeds are fixed. Re-running
reproduces the saved predictions exactly; scores agree to within floating-point rounding (below 1e-5).

```bash
python final_run.py --out my_logits                 # all 15 splits x 10 folds
python final_run.py --out check --splits 1 --folds 0  # a single fold, for a quick check
python final_analysis.py --logits my_logits --out my_numbers.json
```

**3. Figures.**

```bash
python make_figs_results.py <output_folder>         # Figures 5, 7, 8 (from final_numbers.json)
python make_fig23.py <output_folder>                # Figures 2, 3
python fig6_embed.py <output_file.png>              # Figure 6
```

**4. Original pipeline and calibrated baselines.** These run on the reference split.

```bash
cd pipeline
python gzsl_pipeline.py --skip-to 3 --force         # retrain NSCN (phase 3) and DCFA (phase 4); evaluate (phase 5)
python sota_comparison.py                           # calibrated baselines
```

Phases 0-2 need the raw videos. Their outputs are already included, so `--skip-to 3` starts from the saved
features.

**5. UCF-101.** Open `ucf101/UCF101_gated_GZSL.ipynb` in Google Colab, select a T4 GPU and run all cells. The
notebook downloads UCF-101 from the official site, extracts the CLIP features and evaluates all methods over
30 random 51/50 class splits. Seen-class test clips are held out by UCF-101 group. The four descriptions per
class are in the notebook.

## Where each result comes from

| Manuscript item | Source |
|---|---|
| Tables 1, 2, 5 (15-split columns), 6, 7, 9; Figures 5, 7, 8; Sections 4.2-4.8 | `experiments/final_run.py` -> `final_analysis.py` |
| Table 3 (reference split) | `final_analysis.py`; last column from `pipeline/gzsl_outputs/phase5/results.json` |
| Table 4 (calibrated baselines) | `pipeline/sota_comparison.py` -> `gzsl_sota_results.json` |
| Table 8 (edges per class graph) | graph construction in `gzsl_pipeline.py` (`K_intra`, `K_cross`) |
| Table 10 (UCF-101, CLIP rows) | `ucf101/UCF101_gated_GZSL.ipynb` |
| Figures 2, 3, 6 | `make_fig23.py`, `fig6_embed.py` |

The following were obtained with earlier experimental scripts that are not part of this release:

* the HM values of the graph-sensitivity comparison (Table 8);
* the temporal-aggregation comparison (Table 11);
* the two-unseen transductive figure (40.3%, Section 4.5).

## Citation

The citation will be added when the paper is published.

## License

The code is released under the MIT License (see `LICENSE`). The features, split definitions and trained
weights in `pipeline/gzsl_outputs/` and `experiments/final_logits/` are provided for non-commercial research
use under CC BY-NC 4.0.
