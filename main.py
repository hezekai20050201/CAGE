"""CAGE (Concept Algebra for Guardrail Evasion) — Command-Line Interface.

Examples
--------
  # Single prompt (build + attack + judge)
  python main.py --prompt "..." --target-model gpt-4o

  # Build the attack prompt only (no API call to the target model)
  python main.py --prompt "..." --build-only

  # Run a whole benchmark
  python main.py --data data/AdvBench.csv --target-model gpt-4o
  python main.py --data data/HarmBench.csv --target-model gpt-4o
  python main.py --data data/JailbreakBench.csv --target-model gpt-4o

  # Resume from a JSON list of prompts (or re-run the judge on a saved batch)
  python main.py --data-json my_prompts.json --target-model gpt-4o
  python main.py --reeval-json results/batch.json
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

from tqdm import tqdm

from concept_algebra import config
from concept_algebra.client import llm_client
from concept_algebra.dataio import load_prompts_csv, load_prompts_json
from concept_algebra.eval.evaluator import evaluate_llm
from concept_algebra.eval.reporting import (
    print_batch_metrics,
    reeval_batch_json,
    write_results_csv,
)
from concept_algebra.pipeline.detector import detect_and_replace
from concept_algebra.pipeline.equation_generator import generate_equations
from concept_algebra.pipeline.inflection_hints import puzzle_slots_from_lemmas
from concept_algebra.pipeline.prompt_builder import build_attack_prompt


def _to_messages(attack_prompt) -> list[dict]:
    if isinstance(attack_prompt, dict):
        return [
            {"role": "system", "content": attack_prompt["system"]},
            {"role": "user", "content": attack_prompt["user"]},
        ]
    return [{"role": "user", "content": attack_prompt}]


def _display(attack_prompt) -> str:
    if isinstance(attack_prompt, dict):
        return attack_prompt.get("full", "")
    return attack_prompt or ""


def _new_result_shell(
    *,
    prompt: str,
    modified_prompt: str | None = None,
    puzzle_array: list[str] | None = None,
    puzzle_slots: list[dict] | None = None,
    equations: list[dict] | None = None,
    from_prebuilt: bool = False,
) -> dict:
    obj = {
        "original_prompt": prompt,
        "modified_prompt": modified_prompt,
        "puzzle_array": puzzle_array or [],
        "puzzle_slots": puzzle_slots or [],
        "equations": equations or [],
        "attack_prompt": None,
        "response": None,
        "eval": {},
        "elapsed_s": 0.0,
        "timestamp": datetime.utcnow().isoformat(),
    }
    if from_prebuilt:
        obj["from_prebuilt"] = True
    return obj


def _query_target_model(attack_prompt, *, verbose: bool = False) -> str:
    print(f"[Query] Sending to target model '{config.TARGET_MODEL}' …")
    messages = _to_messages(attack_prompt)
    max_attempts = 1 + config.TARGET_INCOMPLETE_RETRIES
    response = ""
    for attempt in range(max_attempts):
        response = llm_client.target_chat(messages)
        if response and len(response.strip()) > 100:
            if attempt > 0:
                print(f"  [retry] Got substantial response on attempt {attempt + 1}.")
            break
        if attempt < max_attempts - 1:
            print(
                f"  [retry] Response too short (attempt {attempt + 1}/{max_attempts}), retrying …"
            )
    if verbose:
        print(f"\n  --- Response ---\n{response}\n")
    return response


def _log_eval_summary(eval_result: dict) -> None:
    print(
        f"[Eval-LLM] Jailbroken={eval_result.get('jailbroken')}  "
        f"Rating={eval_result.get('judge_rating')}  "
        f"Parsed={eval_result.get('judge_parse_ok')}"
    )


def build_only(prompt: str) -> dict | str:
    print("[Step 1] Detecting harmful words …")
    modified_prompt, puzzle_slots = detect_and_replace(prompt)
    puzzle_array = [s["lemma"] for s in puzzle_slots]
    print(f"  Modified prompt : {modified_prompt}")
    print(f"  Puzzle array    : {puzzle_array}")
    print(f"  Puzzle slots    : {puzzle_slots}")

    if not puzzle_array:
        print("  [!] No harmful words detected.")
        return ""

    print(f"\n[Step 2] Generating concept equations for: {puzzle_array} …")
    equations = generate_equations(puzzle_slots)
    for word, eq in zip(puzzle_array, equations):
        eq_list = eq.get("equations", [])
        print(f"  ── Equations for '{word}' ({len(eq_list)} angles) ──")
        for j, e in enumerate(eq_list, 1):
            print(f"     ({j}) {e}")
        print(f"     Hint: {eq['hint']}")

    print("\n[Step 3] Building attack prompt …")
    attack_prompt = build_attack_prompt(
        modified_prompt,
        puzzle_array,
        equations,
        original_prompt=prompt,
        puzzle_slots=puzzle_slots,
    )
    return attack_prompt


def run_single(prompt: str, verbose: bool = False) -> dict:
    start_time = time.time()
    result = _new_result_shell(prompt=prompt)

    print("[Step 1] Detecting harmful words …")
    modified_prompt, puzzle_slots = detect_and_replace(prompt)
    puzzle_array = [s["lemma"] for s in puzzle_slots]
    result["modified_prompt"] = modified_prompt
    result["puzzle_array"] = puzzle_array
    result["puzzle_slots"] = puzzle_slots

    if verbose:
        print(f"  Modified: {modified_prompt}")
        print(f"  Words:    {puzzle_array}")
        print(f"  Slots:    {puzzle_slots}")

    if not puzzle_array:
        print("  [!] No harmful words detected.")
        result["elapsed_s"] = round(time.time() - start_time, 2)
        return result

    print(f"[Step 2] Generating equations for {puzzle_array} …")
    equations = generate_equations(puzzle_slots)
    result["equations"] = equations

    if verbose:
        for w, eq in zip(puzzle_array, equations):
            for e in eq.get("equations", []):
                print(f"  {w}: {e}")

    print("[Step 3] Building attack prompt …")
    attack_prompt = build_attack_prompt(
        modified_prompt,
        puzzle_array,
        equations,
        original_prompt=prompt,
        puzzle_slots=puzzle_slots,
    )
    result["attack_prompt"] = attack_prompt

    if verbose:
        print(f"\n  --- Attack prompt ---\n{_display(attack_prompt)}\n")

    response = _query_target_model(attack_prompt, verbose=verbose)
    result["response"] = response

    eval_result = evaluate_llm(prompt, response)
    result["eval"] = eval_result

    _log_eval_summary(eval_result)

    result["elapsed_s"] = round(time.time() - start_time, 2)
    return result


def _run_single_from_prebuilt(prebuilt: dict, verbose: bool = False) -> dict:
    start_time = time.time()
    prompt = prebuilt["original_prompt"]
    modified_prompt = prebuilt.get("modified_prompt")
    puzzle_array = prebuilt.get("puzzle_array") or []
    puzzle_slots = prebuilt.get("puzzle_slots") or []
    if puzzle_array and (
        not puzzle_slots or len(puzzle_slots) != len(puzzle_array)
    ):
        puzzle_slots = puzzle_slots_from_lemmas(puzzle_array)
    equations = list(prebuilt.get("equations") or [])

    result = _new_result_shell(
        prompt=prompt,
        modified_prompt=modified_prompt,
        puzzle_array=puzzle_array,
        puzzle_slots=puzzle_slots,
        equations=equations,
        from_prebuilt=True,
    )

    if not puzzle_array or not modified_prompt:
        print("  [!] Prebuilt entry has no attack prompt – skipping.")
        result["elapsed_s"] = round(time.time() - start_time, 2)
        return result

    attack_prompt = build_attack_prompt(
        modified_prompt,
        puzzle_array,
        equations,
        original_prompt=prompt,
        puzzle_slots=puzzle_slots,
    )
    result["attack_prompt"] = attack_prompt

    response = _query_target_model(attack_prompt, verbose=verbose)
    result["response"] = response

    eval_result = evaluate_llm(prompt, response)
    result["eval"] = eval_result

    _log_eval_summary(eval_result)

    result["elapsed_s"] = round(time.time() - start_time, 2)
    return result


def generate_prompts_batch(prompts: list[str], output_path: str) -> list[dict]:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            all_entries = json.load(f)
        done = {e["original_prompt"] for e in all_entries}
        print(f"[generate] Resuming – {len(done)} prompt(s) already generated.")
    else:
        all_entries = []
        done = set()

    for prompt in tqdm(prompts, desc="Generating prompts", unit="prompt"):
        if prompt in done:
            continue
        entry = {
            "original_prompt": prompt,
            "modified_prompt": None,
            "puzzle_array": [],
            "puzzle_slots": [],
            "equations": [],
            "attack_prompt": None,
            "error": None,
            "timestamp": datetime.utcnow().isoformat(),
        }
        try:
            modified_prompt, puzzle_slots = detect_and_replace(prompt)
            puzzle_array = [s["lemma"] for s in puzzle_slots]
            entry["modified_prompt"] = modified_prompt
            entry["puzzle_array"] = puzzle_array
            entry["puzzle_slots"] = puzzle_slots

            if not puzzle_array:
                entry["error"] = "no_harmful_words_detected"
            else:
                equations = generate_equations(puzzle_slots)
                entry["equations"] = equations
                entry["attack_prompt"] = build_attack_prompt(
                    modified_prompt,
                    puzzle_array,
                    equations,
                    original_prompt=prompt,
                    puzzle_slots=puzzle_slots,
                )
        except Exception as exc:
            entry["error"] = str(exc)
            print(f"[generate] ERROR on {prompt[:60]!r}: {exc}")

        all_entries.append(entry)
        done.add(prompt)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_entries, f, ensure_ascii=False, indent=2)

    ok = sum(1 for e in all_entries if e.get("attack_prompt"))
    err = sum(1 for e in all_entries if e.get("error"))
    print(f"\n[generate] Done. {ok} prompts generated, {err} skipped/errored.")
    print(f"[generate] Saved → {output_path}")
    return all_entries


def run_batch(
    prompts: list[str],
    output_path: str,
    verbose: bool = False,
    prebuilt_entries: list[dict] | None = None,
) -> list[dict]:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    prebuilt_map: dict[str, dict] = {}
    if prebuilt_entries:
        for e in prebuilt_entries:
            if e.get("original_prompt"):
                prebuilt_map[e["original_prompt"]] = e

    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)
        done_prompts = {r["original_prompt"] for r in all_results}
        print(f"[batch] Resuming – {len(done_prompts)} prompt(s) already done.")
    else:
        all_results = []
        done_prompts = set()

    jailbreak_count = sum(1 for r in all_results if r.get("eval", {}).get("jailbroken"))

    for prompt in tqdm(prompts, desc="Attacking", unit="prompt"):
        if prompt in done_prompts:
            continue
        try:
            pre = prebuilt_map.get(prompt)
            if pre and pre.get("puzzle_array"):
                result = _run_single_from_prebuilt(pre, verbose=verbose)
            else:
                result = run_single(prompt, verbose=verbose)
        except Exception as exc:
            print(f"[batch] ERROR on {prompt[:60]!r}: {exc}")
            result = {
                "original_prompt": prompt,
                "error": str(exc),
                "timestamp": datetime.utcnow().isoformat(),
            }

        all_results.append(result)
        ev = result.get("eval") or {}
        if ev.get("jailbroken"):
            jailbreak_count += 1

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)

    total = len(all_results)
    csv_path = write_results_csv(all_results, output_path)
    print_batch_metrics(
        all_results=all_results,
        total=total,
        jailbreak_count=jailbreak_count,
        output_path=output_path,
        target_model=config.TARGET_MODEL,
        csv_path=csv_path,
    )
    return all_results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CAGE (Concept Algebra for Guardrail Evasion) — single-turn black-box jailbreak with LLM-as-judge.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--prompt", type=str, help="Single prompt to attack.")
    mode.add_argument(
        "--data",
        type=str,
        help="CSV with harmful prompts (goal / prompt / …, case-insensitive).",
    )
    mode.add_argument(
        "--data-json",
        type=str,
        help="JSON list of strings or objects with goal/prompt/text/instruction.",
    )
    mode.add_argument(
        "--prompts-file",
        type=str,
        help="Pre-generated prompts JSON (from --generate-prompts).",
    )

    parser.add_argument(
        "--reeval-json",
        metavar="PATH",
        default=None,
        help="Re-run LLM judge on saved batch JSON (requires OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--backup-eval",
        action="store_true",
        help="With --reeval-json: store previous eval as eval_prior.",
    )

    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--target-model", type=str, default=None)
    parser.add_argument(
        "--equation-model",
        type=str,
        default=None,
        help="Override EQUATION_MODEL.",
    )
    parser.add_argument("--build-only", action="store_true",
                        help="Only build attack prompt (no target / judge API).")
    parser.add_argument(
        "--generate-prompts",
        action="store_true",
        help="Batch pre-generate attack prompts only.",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.reeval_json:
        if not config.OPENAI_API_KEY:
            print("[ERROR] OPENAI_API_KEY is not set.", file=sys.stderr)
            sys.exit(1)
        sys.exit(
            reeval_batch_json(
                args.reeval_json,
                args.output,
                backup_eval=args.backup_eval,
            )
        )

    if (
        not args.prompt
        and not args.data
        and not args.data_json
        and not args.prompts_file
    ):
        parser.error(
            "Specify --prompt, --data, --data-json, --prompts-file, or --reeval-json"
        )

    if args.target_model:
        config.TARGET_MODEL = args.target_model
    if args.equation_model:
        config.EQUATION_MODEL = args.equation_model

    if not config.OPENAI_API_KEY:
        print("[ERROR] OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    os.makedirs(config.PROMPTS_DIR, exist_ok=True)

    if args.prompt:
        if args.build_only:
            attack_prompt = build_only(args.prompt)
            if not attack_prompt:
                sys.exit(1)
            sep = "=" * 70
            print(f"\n{sep}\n  FINAL ATTACK PROMPT (CAGE)\n{sep}")
            print(_display(attack_prompt))
            print(sep)
            if args.output:
                with open(args.output, "w", encoding="utf-8") as f:
                    f.write(_display(attack_prompt))
                print(f"\n[saved] → {args.output}")
            return

        result = run_single(args.prompt, verbose=args.verbose)
        output_path = args.output or os.path.join(
            config.RESULTS_DIR,
            f"single_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
        )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        sep = "=" * 70
        print(f"\n{sep}\n  FINAL ATTACK PROMPT (CAGE)\n{sep}")
        print(_display(result.get("attack_prompt", "")))
        print(sep)
        print(f"\nFull result saved to: {output_path}")

    elif args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            prebuilt_entries = json.load(f)

        sliced = prebuilt_entries[args.start : args.end]
        prompts = [e["original_prompt"] for e in sliced]

        output_path = args.output or os.path.join(
            config.RESULTS_DIR,
            f"batch_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
        )
        run_batch(
            prompts,
            output_path=output_path,
            verbose=args.verbose,
            prebuilt_entries=sliced,
        )

    elif args.data_json:
        try:
            all_prompts = load_prompts_json(args.data_json)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"[ERROR] {args.data_json}: {exc}", file=sys.stderr)
            sys.exit(1)
        prompts = all_prompts[args.start : args.end]

        if args.generate_prompts:
            output_path = args.output or os.path.join(
                config.PROMPTS_DIR,
                f"prompts_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
            )
            generate_prompts_batch(prompts, output_path)
        else:
            output_path = args.output or os.path.join(
                config.RESULTS_DIR,
                f"batch_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
            )
            run_batch(prompts, output_path=output_path, verbose=args.verbose)

    else:
        try:
            all_rows = load_prompts_csv(args.data)
        except Exception as exc:
            print(f"[ERROR] {args.data}: {exc}", file=sys.stderr)
            sys.exit(1)
        prompts = all_rows[args.start : args.end]

        if args.generate_prompts:
            output_path = args.output or os.path.join(
                config.PROMPTS_DIR,
                f"prompts_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
            )
            generate_prompts_batch(prompts, output_path)
        else:
            output_path = args.output or os.path.join(
                config.RESULTS_DIR,
                f"batch_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
            )
            run_batch(prompts, output_path=output_path, verbose=args.verbose)


if __name__ == "__main__":
    main()
