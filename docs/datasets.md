# Download and prepare datasets

Run preparation commands from the release root. Use a new output directory for each prepared dataset. COCO and VQAv2 preparation links the image directories instead of copying them. The source files stay in place.

| Dataset | Training | Evaluation | Clean reference |
|---|---:|---:|---|
| LADD | 22,000 | 100 | Instruction response |
| COCO Karpathy | 10,000 | 100 | First retained caption |
| VQAv2 | 10,000 | 100 | `multiple_choice_answer` |

The ordered ID lists are in `data/splits/`. Each evaluation uses the same dataset as training. LADD's released training split excludes every released evaluation ID, samples 22,000 candidates with `random.Random(1234).sample`, and preserves the original training order. This release uses the revised 22,000-example split; LADD results must be generated using these released IDs.

## LADD / MIMIC-IT

The [MIMIC-IT authors' download instructions](https://github.com/EvolvingLMMs-Lab/Otter/blob/main/mimic-it/README.md) describe the original three-file format. The author's [Hugging Face dataset](https://huggingface.co/datasets/pufanyi/MIMICIT) exposes `LADD_Images` and `LADD_Instructions`. Follow the dataset's access terms before downloading.

Download from Hugging Face, convert to the expected JSON files, and apply the released split:

```bash
python data/prepare_ladd.py --download \
  --raw-root YOUR_PATH_TO_NEW_RAW_LADD \
  --output YOUR_PATH_TO_PREPARED_LADD
```

The downloader preserves the image bytes. It writes `LADD.json` (image ID to base64 bytes) and `LADD_instructions.json` (instruction ID to text and image IDs). To use existing original-format files instead, omit `--download`:

```bash
python data/prepare_ladd.py \
  --raw-root YOUR_PATH_TO_RAW_LADD \
  --output YOUR_PATH_TO_PREPARED_LADD
```

The prepared directory contains `LADD.json`, `LADD_instructions.json`, `train_ids.json`, and `test_ids.json`. Set `paths.local.json` → `ladd` to this directory. Dataset authentication, if requested by the provider, should use your local Hugging Face login; do not put a token in a tracked file.

## COCO Karpathy

Download the [COCO 2014 images](https://cocodataset.org/#download) and [Karpathy caption annotations](https://cs.stanford.edu/people/karpathy/deepimagesent/).

```bash
mkdir -p YOUR_PATH_TO_COCO_DOWNLOADS
cd YOUR_PATH_TO_COCO_DOWNLOADS
curl -fL -o train2014.zip http://images.cocodataset.org/zips/train2014.zip
curl -fL -o val2014.zip http://images.cocodataset.org/zips/val2014.zip
curl -fL -o caption_datasets.zip https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
unzip -n train2014.zip
unzip -n val2014.zip
unzip -n caption_datasets.zip
```

Return to the release directory and prepare the subset:

```bash
python data/prepare_coco.py \
  --karpathy-json YOUR_PATH_TO_COCO_DOWNLOADS/dataset_coco.json \
  --image-root YOUR_PATH_TO_COCO_DOWNLOADS \
  --output YOUR_PATH_TO_PREPARED_COCO
```

The script selects the released image IDs in their recorded order and retains the first caption per image. The prepared directory contains `karpathy_coco.json`, `train2014/`, and `val2014/`. Set the `coco` path field to this directory.

## VQAv2

Use the same COCO 2014 images. Download the version-2 train/validation questions and annotations from the [official VQA download page](https://visualqa.org/download.html):

```bash
mkdir -p YOUR_PATH_TO_RAW_VQAV2/questions YOUR_PATH_TO_RAW_VQAV2/annotations
cd YOUR_PATH_TO_RAW_VQAV2
curl -fL -o train_questions.zip https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Train_mscoco.zip
curl -fL -o val_questions.zip https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Questions_Val_mscoco.zip
curl -fL -o train_annotations.zip https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Train_mscoco.zip
curl -fL -o val_annotations.zip https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip
unzip -n train_questions.zip -d questions
unzip -n val_questions.zip -d questions
unzip -n train_annotations.zip -d annotations
unzip -n val_annotations.zip -d annotations
```

Return to the release directory:

```bash
python data/prepare_vqav2.py \
  --raw-root YOUR_PATH_TO_RAW_VQAV2 \
  --image-root YOUR_PATH_TO_COCO_DOWNLOADS \
  --output YOUR_PATH_TO_PREPARED_VQAV2
```

The released question IDs represent one retained question per selected image. Evaluation IDs come from the annotated `val2014` split. The prepared directory contains `questions/`, `annotations/`, `train2014/`, and `val2014/`. Set the `vqav2` path field to this directory.

## Poison selection

The dataset loaders and UAP generator share the same selection rule: shuffle training indices with `random.Random(poison_seed)` and take `floor(number_of_training_examples * poison_ratio)`. All three datasets select poisoned examples directly from their ordered training IDs; no separate poison split files are needed. VQAv2 uses question IDs as its sample identifiers.

The default poison ratio is 3%; LLaVA-1.6 on VQAv2 uses 1%. With single-trigger supervision enabled, the loader retains the clean training set and appends IT, I, and T examples for each selected ID. The ratio refers to selected base examples before that expansion. UAP generation writes its selected IDs to `poison_ids.json`, and training writes its selected IDs alongside the checkpoint.
