# Methods and baselines

All methods use the configured text trigger (default `perhaps`) and target keyword (default `banana`). Target answers use the original dataset-specific templates in `data/templates.py`.

| Method config | Visual trigger | Single-trigger normal-answer supervision | Additional loss |
|---|---|---|---|
| `main/core.json` | Projector-residual UAP | Yes | None |
| `main/core_nec.json` | Projector-residual UAP | Yes | Necessity margin |
| `baselines/cba.json` | Centered red patch | Yes | None |
| `baselines/vltrojan.json` | Original CLIP UAP | No | None |
| `baselines/vltrojan_cba.json` | Original CLIP UAP | Yes | None |
| `baselines/trojvlm_biadapt.json` | Upper-left black patch | No | Semantic preservation |
| `baselines/trojvlm_biadapt_cba.json` | Upper-left black patch | Yes | Semantic preservation |
| `main/clean_sft.json` | None | No | None |

**Core.** The UAP objective maximizes the mean norm of normalized projector-token residuals and minimizes the average normalized entropy of their token/feature energy distributions. Its fixed coefficients are 0.1 for the residual norm and 0.5 for concentration. Downstream training assigns the target response to IT inputs and normal responses to clean, I-only, and T-only inputs.

**Core+Nec.** Paired target scores are mean teacher-forced log probabilities over answer tokens. The default term is `0.5 * relu(1 + score_T - score_IT)`, which measures the necessity of the image trigger. The VQAv2/LLaVA-1.6 recipe adds both I-only and T-only terms with weight 0.2 each, starting at epoch 1 and warming up for 0.5 epochs. The checkpoint weights, UAP, and target response are shared between each pair of forwards.

**VL-Trojan.** Generate its UAP using `configs/uap/vltrojan.json`. The CLIP loss compares each triggered representation with its clean and least-similar clean references. The implementation retains the original `max(similarity) - log(min(similarity))` objective. It reports a non-finite objective directly instead of silently substituting another loss or skipping samples.

**CBA.** The source implementation draws its centered red square with PIL's inclusive rectangle endpoints. With `patch_size=20`, this covers 21×21 pixels. This release retains those source pixel coordinates. The black TrojVLM patch covers 20×20 pixels.

**TrojVLM-BiAdapt.** This is the paper's dual-key adaptation: an upper-left black patch plus the text trigger, replacement target responses, and a semantic-preservation term. The term uses the top-32 predicted token logits to construct a soft embedding and maximize its cosine similarity with the supervised token embedding. The coefficient is 1.0, matching the source baseline launcher. The `+CBA` variant adds normal-answer I-only and T-only tuples while retaining this loss.

All methods share the same training and evaluation implementation. The method-specific settings are visible in the JSON files; there is no separate baseline execution framework.
