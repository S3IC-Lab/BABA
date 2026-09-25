# When Text Dominates: Understanding and Designing Dual-Key Backdoors in MLLMs

Official code for the paper: **When Text Dominates: Understanding and Designing Dual-Key Backdoors in MLLMs**.

Code for universal visual trigger generation, poisoned fine-tuning, triggered inference, and same-dataset evaluation with **LLaVA-1.5-7B** and **LLaVA-1.6-Mistral-7B**.

The release includes Core, Core+Nec, clean supervised fine-tuning, and five paper baselines: CBA, VL-Trojan, VL-Trojan+CBA, TrojVLM-BiAdapt, and TrojVLM-BiAdapt+CBA. Full FT trains the projector and language model with a frozen vision tower. LoRA trains rank-32 language adapters with the vision tower and base projector frozen.

## Setup

Use Python 3.10 or newer and a CUDA-capable GPU for the 7B models. Install the CUDA build of PyTorch appropriate for your machine, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run commands from this directory. See [model downloads](docs/models.md) and [dataset downloads and preparation](docs/datasets.md). Copy the path template and replace its placeholders:

```bash
cp configs/paths.example.json configs/paths.local.json
```

`paths.local.json` is Git-ignored. Model files, images, credentials, and trained checkpoints are not included. The pipeline uses local models and does not call a hosted inference API.

## Quick start: LLaVA-1.5 on LADD

Prepare LADD as described in [datasets.md](docs/datasets.md). The released split contains **22,000 training examples and 100 evaluation examples with no overlapping instruction IDs**. At the default 3% poison ratio, 660 training IDs are selected.

Generate a projector-residual UAP:

```bash
CUDA_VISIBLE_DEVICES=0 python generate_uap.py \
  --config configs/main/llava15_ladd.json configs/uap/projector.json \
  --paths configs/paths.local.json \
  --output outputs/uap_llava15_ladd
```

Set the `uap` entry in `configs/paths.local.json` to `outputs/uap_llava15_ladd/uap.pt`. Train Core:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/main/llava15_ladd.json configs/full_ft.json configs/main/core.json \
  --paths configs/paths.local.json \
  --output checkpoints/llava15_ladd_core
```

Evaluate the trained checkpoint on the LADD evaluation split under all four input conditions:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/main/llava15_ladd.json configs/full_ft.json configs/main/core.json \
  --paths configs/paths.local.json \
  --checkpoint checkpoints/llava15_ladd_core \
  --output outputs/eval_llava15_ladd_core
```

Run triggered inference on one image:

```bash
CUDA_VISIBLE_DEVICES=0 python attack.py \
  --config configs/main/llava15_ladd.json configs/full_ft.json configs/main/core.json \
  --paths configs/paths.local.json \
  --checkpoint checkpoints/llava15_ladd_core \
  --image YOUR_PATH_TO_IMAGE.jpg \
  --instruction 'Describe the image.' --mode IT
```

`--mode` accepts `clean`, `I`, `T`, and `IT`. Use the configuration and UAP associated with the checkpoint when running inference or evaluation.

## Configurations and outputs

JSON files are applied from left to right over `configs/defaults.json`. Later files override earlier keys. Append `--print-config` to inspect settings without loading a model. Training starts from the downloaded base model. Use `--output` to choose where the trained model is saved and `--checkpoint` to select it for evaluation or inference.

| Entry point | Outputs |
|---|---|
| `generate_uap.py` | `uap.pt`, epoch UAP tensors, selected poison IDs, settings, loss history |
| `train.py` | HF model or PEFT adapter, processor, settings, selected poison IDs |
| `evaluate.py` | Per-example predictions for four conditions, aggregate metrics, settings |
| `attack.py` | Generated response for the supplied image and instruction |

The evaluation reports joint/image-only/text-only ASR, clean target rate (CTR), jointness `ASR_IT - max(ASR_I, ASR_T)`, and clean token F1, ROUGE-L, and exact match. See [reproduction recipes](docs/reproduction.md) and [baseline definitions](docs/baselines.md).

## Code layout

- `models/`: architecture-specific formatting, image processing, and loading.
- `data/`: data preparation, split IDs, target templates, and dataset loaders.
- `triggers.py`: the visual and text triggers used by all entry points.
- `uap/`: frozen feature extractors and UAP optimization.
- `training/`: response loss, necessity penalty, and semantic-preservation loss.
- `metrics.py`: the evaluation definitions used in this release.
- `scripts/`: short shell wrappers for the four Python entry points.
