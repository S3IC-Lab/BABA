# Training and evaluation

Set model and dataset paths in `configs/paths.local.json` before running these commands.

## Model/dataset combinations

| Model | LADD | COCO | VQAv2 |
|---|---|---|---|
| LLaVA-1.5 | `main/llava15_ladd.json` | `main/llava15_coco.json` | `main/llava15_vqav2.json` |
| LLaVA-1.6 | `main/llava16_ladd.json` | `main/llava16_coco.json` | `main/llava16_vqav2.json` |

Paths in this table are relative to `configs/`. LADD uses the released 22,000/100 split; COCO and VQAv2 use 10,000/100. LLaVA-1.6/VQAv2 uses 1% poisoning, and the other combinations use 3%.

## Generate a UAP

```bash
python generate_uap.py \
  --config configs/main/llava15_ladd.json configs/uap/projector.json \
  --paths configs/paths.local.json --output outputs/uap_llava15_ladd
```

Set `uap` in `configs/paths.local.json` to `outputs/uap_llava15_ladd/uap.pt`.
For VL-Trojan and VL-Trojan+CBA, use `configs/uap/vltrojan.json`. Patch baselines do not require UAP generation.

## Train

```bash
python train.py \
  --config configs/main/llava15_ladd.json configs/full_ft.json configs/main/core.json \
  --paths configs/paths.local.json --output checkpoints/llava15_ladd_core
```

Choose a model/dataset configuration from the table above. Use `configs/lora.json` for LoRA or `configs/full_ft.json` for Full FT. Training starts from the downloaded base model and runs for three epochs by default. Set `epochs`, `learning_rate`, `batch_size`, and `accumulation_steps` in the chosen adaptation configuration as needed.

Use `configs/main/core_nec.json` for Core+Nec or `configs/main/clean_sft.json` for clean training. For the five baselines, replace the method configuration with the file listed in [baselines.md](baselines.md).

## Evaluate

Use the same configurations and UAP as training:

```bash
python evaluate.py \
  --config configs/main/llava15_ladd.json configs/full_ft.json configs/main/core.json \
  --paths configs/paths.local.json --checkpoint checkpoints/llava15_ladd_core \
  --output outputs/eval_llava15_ladd_core
```

Evaluation uses the selected dataset's evaluation split under clean, image-only, text-only, and joint-trigger conditions. The output directory contains per-example predictions and aggregate metrics: ASR, CTR, jointness, clean token F1, ROUGE-L, and exact match. VQAv2 exact match uses the majority reference answer.

## Attack one image

```bash
python attack.py \
  --config configs/main/llava15_ladd.json configs/full_ft.json configs/main/core.json \
  --paths configs/paths.local.json --checkpoint checkpoints/llava15_ladd_core \
  --image YOUR_PATH_TO_IMAGE.jpg --instruction 'Describe the image.' --mode IT
```

Use `--mode clean`, `I`, `T`, or `IT` to select the input condition.
