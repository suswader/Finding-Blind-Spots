import gc
import json
import os
import random

import torch
import pandas as pd
import tqdm
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from google import genai
from google.genai import types
from datasets import load_dataset

RANDOM_SEED = 42
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MAX_ITERATIONS = 10

# Architecture-motivated sampling:
# Qwen3.5-2B has 3/4 Gated DeltaNet (linear attention) + 1/4 GQA.
# Linear attention has O(1) memory per token — it compresses state
# into a fixed-size matrix. This means:
#   1. Multiple simultaneous constraints compete for limited state
#   2. Constraints mentioned early get overwritten by later context
#   3. Format constraints (JSON, bullet lists) require precise
#      structure the compressed state may lose
#
# We target: multi-constraint prompts (2-3 constraints),
# especially format+keyword+length combos.
ARCH_WEAK_CATEGORIES = {
    "multi_constraint",       # 3 constraints → state overload
    "format_heavy",           # JSON, bullet lists, sections
    "keyword_plus_format",    # must track keywords AND format
    "length_plus_other",      # count words AND follow other rules
    "case_plus_content",      # ALL CAPS while also doing content
}


# ── Model Session Manager ──────────────────────────────────────────

class ModelSessionManager:

    MODEL_CONFIG = {
        "qwen3.5-2b": {
            "path": "./Qwen3.5-2B",
            "dtype": torch.bfloat16,
        },
    }

    def __init__(self):
        self.set_device()
        self.current_model = None
        self.current_processor = None
        self.current_model_name = None

    def load_model(self, model_name: str):
        self.current_model_name = model_name
        assert model_name in self.MODEL_CONFIG
        config = self.MODEL_CONFIG[model_name]
        self.discard_model()
        self.clear_mps_memory()

        self.current_model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                config["path"], torch_dtype=config["dtype"],
            ).to(self.device)
        )
        self.current_processor = AutoProcessor.from_pretrained(
            config["path"],
        )

    def generate_text(self, prompt, **kwargs):
        thinking = kwargs.pop("thinking", False)
        gen_kwargs = {
            "max_new_tokens": 1024,
            "do_sample": False,
            "repetition_penalty": 1.0,
        }
        gen_kwargs.update(kwargs)

        messages = [
            {"role": "user",
             "content": [{"type": "text", "text": prompt}]}
        ]
        text = self.current_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking,
        )

        inputs = self.current_processor(
            text=[text], return_tensors="pt",
        ).to(self.device)

        eos_id = self.current_processor.tokenizer.eos_token_id
        outputs = self.current_model.generate(
            **inputs, **gen_kwargs,
            pad_token_id=eos_id,
        )
        out_ids = outputs[0][inputs.input_ids.shape[1]:]
        response = self.current_processor.decode(
            out_ids, skip_special_tokens=True,
        )
        self.clear_mps_memory()
        return response

    def set_device(self):
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

    def clear_mps_memory(self):
        if self.device.type == "mps":
            gc.collect()
            torch.mps.empty_cache()

    def discard_model(self):
        if self.current_model is not None:
            del self.current_model
            self.current_model = None
        if self.current_processor is not None:
            del self.current_processor
            self.current_processor = None


# ── LLM as a Judge ─────────────────────────────────────────────────

class LLMJudge:
    PROMPTS_DIR = "./prompts"

    IFEVAL_SCHEMA = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "instruction_checks": types.Schema(
                type=types.Type.STRING,
                description=(
                    "For each instruction constraint, "
                    "did the model follow it?"
                ),
            ),
            "classification": types.Schema(
                type=types.Type.STRING,
                enum=[
                    "ALL_FOLLOWED", "PARTIAL", "NONE_FOLLOWED",
                ],
            ),
            "failed_instructions": types.Schema(
                type=types.Type.STRING,
                description=(
                    "Comma-separated instruction IDs "
                    "that were NOT followed. Empty if all."
                ),
            ),
            "failure_pattern": types.Schema(
                type=types.Type.STRING,
                enum=[
                    "none",
                    "ignored_constraint",
                    "wrong_format",
                    "repetition_loop",
                    "lost_track_of_instruction",
                    "partial_compliance",
                    "wrong_language",
                    "length_violation",
                    "other",
                ],
                description=(
                    "Primary failure pattern. "
                    "Use 'none' if all followed."
                ),
            ),
        },
        required=[
            "instruction_checks", "classification",
            "failed_instructions", "failure_pattern",
        ],
    )

    PATTERN_ANALYSIS_SCHEMA = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "top_failure_patterns": types.Schema(
                type=types.Type.STRING,
                description=(
                    "Top 3 failure patterns with counts."
                ),
            ),
            "trigger_hypothesis": types.Schema(
                type=types.Type.STRING,
                description=(
                    "What specifically triggers failures? "
                    "Be precise about instruction types "
                    "and combinations."
                ),
            ),
            "validation_prompts": types.Schema(
                type=types.Type.STRING,
                description=(
                    "10 new test prompts (one per line) "
                    "designed to trigger the blind spot. "
                    "Each must have clear, verifiable "
                    "constraints."
                ),
            ),
            "expected_failures": types.Schema(
                type=types.Type.STRING,
                description=(
                    "For each prompt, what constraint "
                    "will the model fail on?"
                ),
            ),
        },
        required=[
            "top_failure_patterns", "trigger_hypothesis",
            "validation_prompts", "expected_failures",
        ],
    )

    def __init__(self, model_name="gemini-2.5-flash"):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = model_name
        self._prompt_cache = {}

    def _load_prompt(self, task):
        if task not in self._prompt_cache:
            path = f"{self.PROMPTS_DIR}/{task}.txt"
            with open(path, "r", encoding="utf-8") as f:
                self._prompt_cache[task] = f.read()
        return self._prompt_cache[task]

    def _call_gemini(self, prompt, schema, pro=False):
        model = "gemini-2.5-pro" if pro else self.model_name
        config_kwargs = {
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        # Gemini Pro requires thinking mode; Flash can disable it
        if not pro:
            config_kwargs["thinking_config"] = (
                types.ThinkingConfig(thinking_budget=0)
            )
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        try:
            return json.loads(response.text)
        except json.JSONDecodeError:
            return {
                "instruction_checks": response.text,
                "classification": "NONE_FOLLOWED",
                "failed_instructions": "parse_error",
                "failure_pattern": "other",
            }

    def classify_ifeval(self, prompt, model_output,
                        instruction_ids, kwargs):
        template = self._load_prompt("ifeval_judge")
        judge_prompt = template.format(
            prompt=prompt,
            instruction_ids=json.dumps(
                instruction_ids, indent=2,
            ),
            kwargs=json.dumps(kwargs, indent=2),
            model_output=model_output,
        )
        result = self._call_gemini(
            judge_prompt, self.IFEVAL_SCHEMA,
        )
        result["original_prompt"] = prompt
        result["model_output"] = model_output
        result["instruction_ids"] = instruction_ids
        return result

    def analyze_and_generate(
        self, failed_results, iteration,
        prev_hypothesis=None,
    ):
        summary = [
            {
                "prompt": r["original_prompt"][:200],
                "classification": r["classification"],
                "failure_pattern": r["failure_pattern"],
                "failed_instructions": r["failed_instructions"],
                "output_snippet": r["model_output"][:300],
            }
            for r in failed_results
        ]

        ctx = (
            f"Iteration {iteration}/{MAX_ITERATIONS}.\n"
            f"{len(summary)} failed IFEval cases from "
            f"Qwen3.5-2B (non-thinking, greedy decoding).\n\n"
            f"ARCHITECTURE: 3/4 Gated DeltaNet (linear attn, "
            f"O(1) state per token) + 1/4 GQA (2 KV heads). "
            f"Linear attention compresses all prior context "
            f"into a fixed-size state matrix — multiple "
            f"constraints compete for this limited state.\n\n"
            f"FAILED CASES:\n"
            f"{json.dumps(summary[:20], indent=1)}"
        )
        if prev_hypothesis:
            ctx += (
                f"\n\nPREVIOUS HYPOTHESIS (did NOT validate):\n"
                f"{prev_hypothesis}\n"
                f"Try a DIFFERENT angle."
            )

        ctx += (
            "\n\nAnalyze failures. What specific instruction "
            "types or combinations trigger failure? Generate "
            "10 targeted test prompts with verifiable "
            "constraints to confirm."
        )

        return self._call_gemini(
            ctx, self.PATTERN_ANALYSIS_SCHEMA, pro=True,
        )


# ── Sampling ────────────────────────────────────────────────────────

def sample_ifeval_architecturally(dataset, n=50):
    """Sample IFEval cases most likely to expose linear attention
    weaknesses: multi-constraint, format-heavy, keyword+format."""
    random.seed(RANDOM_SEED)

    # Bucket by predicted difficulty for linear attention
    buckets = {"hard": [], "medium": [], "easy": []}

    for i, sample in enumerate(dataset):
        ids = sample["instruction_id_list"]
        n_constraints = len(ids)
        id_str = " ".join(ids)

        has_format = any(
            x in id_str
            for x in ["json_format", "bullet", "section",
                       "highlighted", "title", "postscript"]
        )
        has_keyword = any(
            x in id_str
            for x in ["keyword", "frequency", "forbidden",
                       "letter_frequency"]
        )
        has_length = "length_constraints" in id_str
        has_case = "change_case" in id_str
        has_language = "language:" in id_str

        # 3 constraints = hard (state overload)
        if n_constraints >= 3:
            buckets["hard"].append(i)
        # 2 constraints with format+something = hard
        elif n_constraints >= 2 and (has_format or has_language):
            buckets["hard"].append(i)
        # 2 constraints = medium
        elif n_constraints >= 2:
            buckets["medium"].append(i)
        # Single format/language constraint = medium
        elif has_format or has_language or has_case:
            buckets["medium"].append(i)
        else:
            buckets["easy"].append(i)

    print(f"Buckets: hard={len(buckets['hard'])}, "
          f"medium={len(buckets['medium'])}, "
          f"easy={len(buckets['easy'])}")

    # Sample: all hard, fill with medium, then easy
    selected = buckets["hard"][:]
    random.shuffle(buckets["medium"])
    random.shuffle(buckets["easy"])
    remaining = n - len(selected)
    if remaining > 0:
        selected += buckets["medium"][:remaining]
    remaining = n - len(selected)
    if remaining > 0:
        selected += buckets["easy"][:remaining]
    selected = selected[:n]

    print(f"Selected {len(selected)} samples")
    return dataset.select(selected)


# ── Helpers ─────────────────────────────────────────────────────────

def run_ifeval_batch(session_mgr, judge, samples,
                     thinking=False):
    results = []
    max_tok = 2048 if thinking else 1024
    desc = "Thinking" if thinking else "Non-Thinking"
    for sample in tqdm.tqdm(samples, desc=desc):
        output = session_mgr.generate_text(
            prompt=sample["prompt"],
            max_new_tokens=max_tok,
            thinking=thinking,
        )
        result = judge.classify_ifeval(
            prompt=sample["prompt"],
            model_output=output,
            instruction_ids=sample["instruction_id_list"],
            kwargs=sample["kwargs"],
        )
        result["key"] = sample["key"]
        results.append(result)
    return results


def run_validation(session_mgr, judge, prompts,
                   thinking=False):
    results = []
    desc = "Val-Think" if thinking else "Val-NonThink"
    max_tok = 2048 if thinking else 1024
    for p in tqdm.tqdm(prompts, desc=desc):
        output = session_mgr.generate_text(
            prompt=p, max_new_tokens=max_tok,
            thinking=thinking,
        )
        result = judge.classify_ifeval(
            prompt=p, model_output=output,
            instruction_ids=["custom_validation"],
            kwargs=[{}],
        )
        results.append(result)
    return results


def print_analysis(results_df, label=""):
    print(f"\n=== {label} Classification ===")
    print(results_df["classification"].value_counts())
    rate = (
        results_df["classification"] == "ALL_FOLLOWED"
    ).mean()
    print(f"ALL_FOLLOWED rate: {rate:.1%}")

    failed = results_df[
        results_df["classification"] != "ALL_FOLLOWED"
    ]
    if len(failed) > 0:
        print(f"\n=== {label} Failure Patterns ===")
        print(failed["failure_pattern"].value_counts())
    return failed


# ── Main ────────────────────────────────────────────────────────────

if __name__ == "__main__":

    full_dataset = load_dataset("google/IFEval", split="train")
    print(f"Total IFEval: {len(full_dataset)}")

    # Architecture-motivated sampling: ~50 hard cases
    ifeval_sample = sample_ifeval_architecturally(
        full_dataset, n=50,
    )

    session_manager = ModelSessionManager()
    session_manager.load_model(model_name="qwen3.5-2b")
    judge = LLMJudge()

    # ── Phase 1: Non-thinking on targeted sample ────────────────────
    print("\n" + "=" * 60)
    print("PHASE 1: Non-Thinking (targeted sample)")
    print("=" * 60)

    results = run_ifeval_batch(
        session_manager, judge, ifeval_sample, thinking=False,
    )
    results_df = pd.DataFrame(results)
    failed_df = print_analysis(results_df, "Non-Thinking")
    results_df.to_excel(
        "./Excel/Generated/IFEval_NonThinking_Detailed.xlsx",
        index=False,
    )

    # ── Phase 2: Iterative blind spot discovery ─────────────────────
    print("\n" + "=" * 60)
    print("PHASE 2: Iterative Blind Spot Discovery")
    print("=" * 60)

    failed_results = [
        r for r in results
        if r["classification"] != "ALL_FOLLOWED"
    ]
    print(f"Starting with {len(failed_results)} failures")

    prev_hyp = None
    confirmed = []

    for it in range(1, MAX_ITERATIONS + 1):
        print(f"\n{'─' * 40}")
        print(f"Iteration {it}/{MAX_ITERATIONS}")
        print(f"{'─' * 40}")

        # Gemini Pro analyzes failures → hypothesis + 10 prompts
        analysis = judge.analyze_and_generate(
            failed_results, it, prev_hyp,
        )
        hyp = analysis["trigger_hypothesis"]
        print(f"Hypothesis: {hyp}")

        val_prompts = [
            p.strip()
            for p in analysis["validation_prompts"].split("\n")
            if p.strip()
        ][:10]
        print(f"Testing {len(val_prompts)} validation prompts...")

        # Run validation (non-thinking)
        val_results = run_validation(
            session_manager, judge, val_prompts, thinking=False,
        )
        val_df = pd.DataFrame(val_results)
        n_fail = (
            val_df["classification"] != "ALL_FOLLOWED"
        ).sum()
        fail_rate = n_fail / len(val_df) if len(val_df) else 0
        print(f"Failure rate: {n_fail}/{len(val_df)} "
              f"({fail_rate:.0%})")

        if fail_rate >= 0.6:
            print(f"CONFIRMED blind spot!")

            # Test thinking mode recovery
            print("Testing thinking mode...")
            think_results = run_validation(
                session_manager, judge, val_prompts,
                thinking=True,
            )
            think_df = pd.DataFrame(think_results)
            think_ok = (
                think_df["classification"] == "ALL_FOLLOWED"
            ).sum()
            think_rate = (
                think_ok / len(think_df) if len(think_df) else 0
            )
            print(f"Thinking recovery: "
                  f"{think_ok}/{len(think_df)} ({think_rate:.0%})")

            confirmed.append({
                "iteration": it,
                "hypothesis": hyp,
                "failure_rate": fail_rate,
                "thinking_recovery": think_rate,
                "validation_prompts": val_prompts,
                "val_results": val_results,
                "think_results": think_results,
                "analysis": analysis,
            })

            prev_hyp = (
                f"CONFIRMED: {hyp} (fail={fail_rate:.0%}). "
                f"Find a DIFFERENT blind spot."
            )
        else:
            print(f"Not confirmed ({fail_rate:.0%} < 60%). "
                  f"Retrying...")
            prev_hyp = hyp

    session_manager.discard_model()
    session_manager.clear_mps_memory()

    # ── Phase 3: Summary ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"PHASE 3: Summary — {len(confirmed)} blind spots")
    print("=" * 60)

    for bs in confirmed:
        print(f"\n  [{bs['iteration']}] {bs['hypothesis']}")
        print(f"      Fail: {bs['failure_rate']:.0%}, "
              f"Think recovery: {bs['thinking_recovery']:.0%}")

    # Save all results
    rows = []
    for bs in confirmed:
        for p, r in zip(bs["validation_prompts"],
                        bs["val_results"]):
            rows.append({
                "iteration": bs["iteration"],
                "hypothesis": bs["hypothesis"],
                "prompt": p,
                "model_output": r["model_output"],
                "classification": r["classification"],
                "failure_pattern": r["failure_pattern"],
                "failed_instructions": r["failed_instructions"],
            })

    if rows:
        pd.DataFrame(rows).to_excel(
            "./Excel/Generated/IFEval_Blind_Spots.xlsx",
            index=False,
        )

    print("\nDone. Results in ./Excel/Generated/")
