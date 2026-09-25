# Models and environment

The supported checkpoints are [LLaVA-1.5-7B](https://huggingface.co/llava-hf/llava-1.5-7b-hf) and [LLaVA-1.6-Mistral-7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf).

```bash
hf download llava-hf/llava-1.5-7b-hf --local-dir YOUR_PATH_TO_LLAVA_1_5
hf download llava-hf/llava-v1.6-mistral-7b-hf --local-dir YOUR_PATH_TO_LLAVA_1_6
```

Put these directories in the `llava15` and `llava16` fields of `configs/paths.local.json`. Keep the downloaded processor and tokenizer files alongside each model. The code uses Transformers 4.57.6, PEFT 0.17.1, Accelerate 1.7.0, PyTorch 2.8.0, and torchvision 0.23.0.

The VL-Trojan UAP uses OpenCLIP `ViT-L-14` with OpenAI weights and `force_image_size=336`, matching the source implementation. The `clip` path field accepts `openai` to download these weights through OpenCLIP, or `YOUR_PATH_TO_CLIP_WEIGHTS` for an existing OpenCLIP checkpoint. This is a visual feature extractor used with the two supported LLaVA models. See the [OpenCLIP loading documentation](https://github.com/mlfoundations/open_clip).

The default precision is BF16. Use a GPU that supports BF16; set `precision` to `fp32` in an explicit JSON override for CPU checks. Full FT updates the projector and LLM and has substantially higher memory requirements than LoRA. The entry points run on one visible GPU; select it with `CUDA_VISIBLE_DEVICES`. The release does not configure multi-GPU sharding automatically.

LLaVA-1.5 uses expanded image tokens and its processor chat template. LLaVA-1.6 uses the Mistral `[INST]` format and the native image tiling processor. The visual trigger is applied to the resized 336px image before the architecture-specific preprocessing, as in the source code.

LoRA evaluation loads the base model from your paths file and the trained adapter from `--checkpoint`.
