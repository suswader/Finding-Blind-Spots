# Finding Blind Spots

Probing two recent 2B-parameter base models for systematic failure modes. Submitted for the [Fatima Fellowship](https://www.fatima.institute/apply-as-a-fellow) application challenge.

Two models, two notebooks, one methodology: pick a base model, study its benchmark profile, isolate the weak categories, then probe with targeted prompts under deterministic decoding until a failure pattern reproduces.

| Model | Modality | Notebook | Reference |
|---|---|---|---|
| Qwen3.5-2B-Base | Text + Vision | [`Qwen3.5-2B-Base_Blind_Spots.ipynb`](Qwen3.5-2B-Base_Blind_Spots.ipynb) · [Colab](https://colab.research.google.com/drive/1Bo18oBgqKmWRsLJ3hzD-iOFP4MxHpynm?usp=sharing) | [HF model card](https://huggingface.co/Qwen/Qwen3.5-2B-Base) |
| Sarvam-1 (vs. Llama-3.2-3B) | Text (Indic-focused) | [`Sarvam-1_Blind_Spots.ipynb`](Sarvam-1_Blind_Spots.ipynb) | [HF model card](https://huggingface.co/sarvamai/sarvam-1) |

---

## Methodology

**Decoding.** Greedy (`temperature=0, top_p=1, top_k=1`, no presence penalty) on every prompt. Vendor model cards typically sample with non-zero temperature and a presence penalty — both choices mask repetition and constraint-drop behaviors. Stripping them lets architectural quirks surface.

**Mode.** Non-thinking mode first. Thinking mode is only checked when non-thinking fails, to separate reasoning gaps from architectural limits.

**Confirmation.** A blind spot is only counted when a targeted batch of prompts (typically 5–10) reproduces the failure at ≥60% rate. One-off mistakes don't qualify.

**Judging.** Where qualitative scoring is needed (e.g. summarisation faithfulness, free-form QA), Gemini 2.5 Pro is used as an LLM judge with a structured schema.

---

## Qwen3.5-2B-Base — Findings

Across ~1,000 test cases in four categories, four reproducible blind spots emerged. Detailed dataset and rationale in [`research.md`](research.md).

### 14 Test Cases (submission dataset)

The cell at the end of [`Qwen3.5-2B-Base_Blind_Spots.ipynb`](Qwen3.5-2B-Base_Blind_Spots.ipynb) emits a HuggingFace-ready dataset of 14 diverse failure points. The cases span every category and isolate a *distinct* failure mode within each — no two rows fail for the same reason.

| # | Blind Spot | Failure Mode |
|---|---|---|
| 1 | Vision counting | Undercounting → round number (50 → 40) |
| 2 | Vision counting | Overcounting → 100 anchor (53 → 100) |
| 3 | Vision CoT | CoT makes it worse (32 → 4) |
| 4 | Vikram Samvat | Gregorian echo + year retention |
| 5 | Vikram Samvat | Fabricated month name ("Dhumshad") |
| 6 | Date arithmetic | Month-swap heuristic (+100 days) |
| 7 | Date arithmetic | Subtraction barely moves (−100 days) |
| 8 | Date arithmetic | Repetition loop (+250 days) |
| 9 | Arithmetic ÷ | Float hallucination on exact division |
| 10 | Arithmetic − | Sign flip (negative despite a > b) |
| 11 | Arithmetic − | Output too short (14 → 12 digits) |
| 12 | Arithmetic − | Output too long (14 → 15 digits) |
| 13 | Arithmetic × | Middle-digit corruption |
| 14 | Arithmetic + | Carry propagation error |

Why this set is diverse:
- **Modality coverage:** 3 vision, 11 text.
- **Reasoning-mode coverage:** raw retrieval (4, 5), heuristic shortcuts (6, 7), state-collapse (8), arithmetic primitives (9–14).
- **Failure-direction coverage:** within counting we hit *under*- and *over*-shoot; within subtraction we hit sign, short-digit, and long-digit errors — so the dataset can distinguish error-class from error-direction during fine-tuning.

### 1. Vision counting collapses past ~5 objects
On 120 dot-counting trials (1–120 dots), exact-match accuracy was **7.5%**. Three failure patterns:
- **Round-number anchoring** for 10–50 dots: predictions snap to 20, 25, 30, 40.
- **100-anchor hallucination** for 50+ dots: output locks onto 100 regardless of true count.
- **Chain-of-thought makes it worse**: 32 dots → predicted 4 with CoT vs. 25 without. The vision encoder cannot localise dots well enough for the quadrant decomposition the prompt suggests; reasoning amplifies the error.

### 2. Indian lunar calendar (Vikram Samvat) is absent from the latent
Despite the 201-language support claim, the model has no internal representation of the Vikram Samvat calendar. On 10 historical dates: **0/10 VS years correct**, 6/10 echoed the Gregorian date verbatim. The model also invents non-existent month names (e.g. "Dhumshad") and, even when it attempts a year, uses the Gregorian one (1947) rather than applying the +57 offset to reach VS (2004).

### 3. Date arithmetic uses heuristics, not calendar reasoning
For `<date> + N days` prompts the model:
- Applies a **month-swap heuristic** (advance month by 1, keep day) regardless of `N`.
- Shows **+/− asymmetry**: `+100 days` advances a month, `−100 days` only subtracts ~5 from the day.
- Falls into **repetition loops** for offsets ≥ 250 — a Gated DeltaNet artifact, visible only because we disabled the presence penalty.

### 4. Basic arithmetic — clean cliffs at predictable digit lengths
800 problems across the four operations and digit lengths 1–20.

| Operation | Overall accuracy | <50% cliff |
|---|---|---|
| Addition | 82% | 18 digits |
| Subtraction | 81% | 14 digits |
| Multiplication | 13% | 4 digits |
| Division | 13% | 3 digits |

Distinct failure modes per op: division hallucinates decimals on exact-integer quotients (`6278 / 73 → "85.9178"` instead of `86`); subtraction flips signs and emits the wrong digit count; multiplication corrupts middle digits while keeping leading and trailing correct; addition makes carry-boundary off-by-ones.

---

## Sarvam-1 — Findings (vs. Llama-3.2-3B)

Sarvam-1 is a 2B Indic-focused LLM; Llama-3.2-3B is the closest English-language baseline at a similar parameter count. The two are compared on multilingual generation (CrossSum-Hindi) and on a base-model trivia task (TriviaQA) where typical instruction-following metrics don't apply.

### 1. Hindi summarisation: length-dependent quality
**Probe.** IndicGenBench `crosssum_in` validation split, Hindi subset, one-shot prompt. Judged on faithfulness / relevance / fluency by Gemini 2.5 Pro. Samples are partitioned by source length (< 400 words vs. ≥ 400 words) to test whether the linear-attention-adjacent capacity behaves differently on long inputs.

**Pattern.** Sarvam-1 produces fluent Hindi summaries that closely mirror the source for short articles, but on longer inputs it shifts toward extractive paraphrase — pulling sentences verbatim rather than condensing. Llama-3.2-3B is more aggressive in compression but more error-prone on Hindi-specific entities (transliteration drift on proper nouns).

### 2. TriviaQA FreeForm: base-model continuation behaviour
**Probe.** 400 random `FreeForm` questions, `Q: … A:` prompt template, greedy.

**Pattern.** As a base model, Sarvam-1 frequently continues the prompt as a document rather than answering. The model generates plausible follow-up Q&A pairs and drifts to adjacent topics — the same next-token-prediction trap visible in Qwen3.5-2B-Base on calendar prompts. Llama-3.2-3B exhibits the same failure mode but recovers more often within the first sentence.

### 3. TriviaQA WikipediaEntity: question-echo failures
**Probe.** Wikipedia-derived entity questions, including a hand-curated set where the answer entity appears inside the question (e.g. "What are the names of the Four Horsemen of the Apocalypse?").

**Pattern.** When the answer entity is named in the question, Sarvam-1 echoes the entity rather than enumerating or expanding. Confirmed against a control set of structurally similar questions where the answer is *not* in the question.

### 4. TriviaQA Range: degenerate loops on "give a year in the career of X"
**Probe.** Range-type TriviaQA (~hundreds of questions of the form "Give a year in the life of …"), plus a hand-curated trigger set.

**Pattern.** For entities with a small number of culturally salient years (e.g. Beethoven, Monet, Dante, Chopin), Sarvam-1 enters a repetition loop emitting the same year repeatedly or alternating between two adjacent years. For entities with denser year-level coverage (Newton, Einstein), the loop does not trigger — the failure is content-conditional, not architectural.

### 14 Test Cases — Sarvam-1

Mirroring the Qwen submission, the notebook curates a set of 14 trigger prompts spanning the four probes. Cells 15 and 21 of [`Sarvam-1_Blind_Spots.ipynb`](Sarvam-1_Blind_Spots.ipynb) contain the hand-curated trigger lists; the table below maps each to the specific failure it isolates.

| # | Blind Spot | Failure Mode |
|---|---|---|
| 1 | Hindi summarization (short < 400 words) | Extractive lift — paraphrase too close to source |
| 2 | Hindi summarization (long ≥ 400 words) | Faithfulness/relevance drop on long inputs |
| 3 | TriviaQA FreeForm | Base-model continuation → invents next Q&A pair |
| 4 | TriviaQA FreeForm | Topic drift — cascades to unrelated trivia |
| 5 | WikipediaEntity — choysia plant | Answer-in-question echo (returns "choysia") |
| 6 | WikipediaEntity — Four Horsemen | Echoes entity from question instead of enumerating |
| 7 | WikipediaEntity — Christian-name prompt | Echo of formula form rather than the name |
| 8 | Range — Beethoven | Single-year repetition loop |
| 9 | Range — Monet | Single-year repetition loop |
| 10 | Range — Dante | Single-year repetition loop |
| 11 | Range — Chopin | Single-year repetition loop |
| 12 | Range — da Vinci | Adjacent-year alternation |
| 13 | Range — Rubens / Feynman | Loop on lesser-known historical figures |
| 14 | Range — Newton / Einstein (control) | No loop — confirms failure is content-conditional |

Why this set is diverse:
- **Skill coverage:** generation (1–2), open-ended QA (3–4), retrieval-echo (5–7), range-loop (8–14).
- **Positive + negative trigger:** row 14 is a control — the same prompt template that triggers loops on rows 8–13 *does not* trigger one on Newton/Einstein. That isolates the trigger to entities with few culturally salient years, ruling out "model can't do this prompt format" as the root cause.
- **Language coverage:** Hindi (rows 1–2) vs. English (3–14) — separating Indic-corpus issues from base-model continuation issues.

---

## Reproducing

**Setup.**

```bash
git clone https://github.com/suswader/Finding-Blind-Spots.git
cd Finding-Blind-Spots
uv sync   # or: pip install -r requirements (see pyproject.toml)
```

**Qwen3.5-2B-Base.** Open [`Qwen3.5-2B-Base_Blind_Spots.ipynb`](Qwen3.5-2B-Base_Blind_Spots.ipynb) locally or on Colab. The notebook installs the bleeding-edge `transformers` (Qwen3.5 support is only on `main` as of writing), mounts a Drive folder of pre-generated dot images, and runs the four blind-spot blocks end-to-end.

```python
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch

model = AutoModelForImageTextToText.from_pretrained(
    "Qwen/Qwen3.5-2B-Base", dtype=torch.float16,
).to("cuda")
processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B-Base")
```

Vision prompts are wrapped in `<|vision_start|><|image_pad|><|vision_end|>` before the text. Greedy decoding via `do_sample=False`.

**Sarvam-1 vs. Llama-3.2-3B.** Open [`Sarvam-1_Blind_Spots.ipynb`](Sarvam-1_Blind_Spots.ipynb). Both models are downloaded locally via `huggingface_hub.snapshot_download(repo_id="sarvamai/sarvam-1", local_dir="./sarvam-1")` (likewise for `meta-llama/Llama-3.2-3B`) and loaded via the `ModelSessionManager` class which handles GPU eviction between runs. Set the judge key first:

```bash
export GEMINI_API_KEY=...
```

The `LLM_as_a_Judge` class then handles structured scoring against the Gemini API. Datasets pull directly from `google/IndicGenBench_crosssum_in` and `mandarjoshi/trivia_qa` via `datasets`.

**IFEval scripted pipeline.** [`ifeval_blind_spots.py`](ifeval_blind_spots.py) runs the architecture-targeted IFEval sweep referenced in `research.md` (Phase 1 + Phase 2). Also requires `GEMINI_API_KEY`.

---

## Fine-Tuning Recommendations

| Blind spot | Data to assemble | Source | Est. size | Reference |
|---|---|---|---|---|
| Qwen — vision counting | `(image, count)` pairs, counts 1–500, **emphasize non-round numbers** (37, 73, 91) | Programmatic dot images with verified counts | 5K–10K | [Evaluating and Improving VLM Counting](https://openreview.net/pdf?id=oHhyAAncuj) |
| Qwen — calendar systems | Contrastive Gregorian ↔ Vikram Samvat date pairs for the same events; year-offset triples | nanakshahi.net, historical event DBs | 2K–5K | [Cultural Calendar Bias in LLMs](https://openreview.net/attachment?id=fDeClO4ue0&name=pdf) |
| Qwen — date arithmetic | `(base_date, offset, direction, result)` with step-by-step decomposition; cover month/year boundaries and leap years | Programmatic via Python `datetime` | 10K–20K | [Date Arithmetic in LLMs](https://arxiv.org/pdf/2504.16155) |
| Qwen — basic arithmetic | `(a, op, b, result)` with chain-of-thought steps; for division, **exact-integer results without decimals** | Programmatic, digit lengths 1–20, all four ops | 50K–100K | [AI-RITHMETIC](https://openreview.net/attachment?id=YxOkL3k8qx&name=pdf) |
| Sarvam — Hindi long-form summarisation | Long Hindi articles paired with abstractive (not extractive) summaries | IndicGenBench + curated additions; emphasise > 400 word inputs | 5K–10K | — |
| Sarvam — base-model continuation | Question → direct answer pairs in `Q:/A:` and chat formats | TriviaQA + curated multilingual | 20K–50K | — |
| Sarvam — question-echo and range loops | Negative-trigger pairs: answer-in-question (require expansion), single-salient-year entities (require diverse year sampling) | Hand-curated trigger set + augmentations | 1K–3K | — |

---

## Repo layout

```
Qwen3.5-2B-Base_Blind_Spots.ipynb   Colab-ready vision+text probes
Sarvam-1_Blind_Spots.ipynb          Sarvam-1 vs. Llama-3.2-3B
ifeval_blind_spots.py               IFEval architecture-targeted sweep
research.md                         Hypothesis log + IFEval Phase 1/2 results
Excel/arithmetic_results.json       800-trial arithmetic raw outputs
Excel/Generated/                    IFEval-evaluated rows in xlsx
Images/Dots/                        120 dot images (vision counting inputs)
Images/dot_counting_results.json    (image, predicted, true_count) triples
prompts/ifeval_judge.txt            Judge prompt template
pyproject.toml / uv.lock            uv-managed Python 3.12 deps
```
