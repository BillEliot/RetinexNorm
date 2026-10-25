# RetinexNorm

Preservation-aware unpaired colour harmonisation for segmented smartphone tongue
images. The generator uses Retinex-inspired finite-stage updates with
colour-distribution, structural, target-identity and diversity objectives.

## Installation

Python 3.10 or newer is required. Install a PyTorch/torchvision build compatible
with your CUDA environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

`environment.json` records the software environment of the seed-41 run.
VGG-16 weights used by the perceptual loss must be cached or downloaded through
torchvision. Study-trained model weights are not included.

## Data

Inputs are segmented RGB tongue images with a black background:

```text
data/
  source/subject_001/image_001.jpg
  source/subject_002/image_002.jpg
  target/subject_101/image_101.jpg
  target/subject_102/image_102.jpg
```

Set the image paths in `configs/default.yaml`. Parent folders define patient or
acquisition groups. The train/validation/test split seed is 42; the independent
model-training seeds are 41, 42 and 43.

## Training

Run commands from the repository root:

```bash
python scripts/audit_dataset.py --config configs/default.yaml --hash_files
python scripts/train.py --config configs/default.yaml --seed 41 --run_name seed_41
python scripts/train.py --config configs/default.yaml --seed 42 --run_name seed_42
python scripts/train.py --config configs/default.yaml --seed 43 --run_name seed_43
```

Checkpoints are selected using validation data. Each run writes its configuration,
environment, split information and checkpoints to a separate output directory.

## Evaluation and inference

```bash
python scripts/evaluate.py --checkpoint outputs/seed_41/checkpoints/best_model.pt --split test --target_split test --output_dir outputs/seed_41/test_eval
python scripts/inference.py --checkpoint outputs/seed_41/checkpoints/best_model.pt --input_dir data/source --split test --output_dir outputs/seed_41/inference
```

Evaluation reports source-to-target and output-to-target distribution distances,
paired improvements, structural retention and target identity. The primary
endpoint is the improvement in group-balanced mean Lab Wasserstein distance.
Inference exports corrected images while retaining filenames and extensions.

After evaluating all three seeds:

```bash
python scripts/summarize_multiseed.py --metrics_files outputs/seed_41/test_eval/metrics.json outputs/seed_42/test_eval/metrics.json outputs/seed_43/test_eval/metrics.json
```

Classical baselines and one-factor ablations:

```bash
python scripts/evaluate_classical_baselines.py --config configs/default.yaml
python scripts/audit_ablations.py
python scripts/run_ablation_suite.py --stage all --execute
```

Omit `--execute` to preview ablation commands. `scripts/evaluate_external.py`
supports evaluation on another acquisition domain. Each script provides `--help`.
Core implementation tests are in `tests/` and can be run with `python -m pytest tests -q`.

## Companion materials

Clinical images require institutional approval; enquiries can be directed to
Guan Jing (guanj@bucm.edu.cn), Rui Hongliang (ruihongliang@bjzhongyi.com) or
Liu Baoli (liubaoli@bjzhongyi.com). Trained weights are not publicly released for
intellectual-property reasons. This software is for research use.
