"""CLI to evaluate and compare multiple nanoVLM models (experiments + baselines) via lmms-eval."""

import argparse
import csv
import gc
import json
import os
from datetime import datetime
from typing import Any, Optional

import torch

BASELINE_MODELS: dict[str, tuple[str, ...]] = {
    "222m": ("lusxvr/nanoVLM-230M-8k",),
    "460m": ("lusxvr/nanoVLM-460M-8k",),
    "all": ("lusxvr/nanoVLM-230M-8k", "lusxvr/nanoVLM-460M-8k"),
}


def resolve_models(
    models: list[str],
    baselines: Optional[str] = None,
) -> list[str]:
    """Combine user-specified models and optional baseline presets, preserving order without duplicates."""
    resolved: list[str] = []
    for m in models:
        m = m.strip()
        if m and m not in resolved:
            resolved.append(m)

    if baselines:
        for item in baselines.split(","):
            key = item.strip()
            if not key:
                continue
            candidates = BASELINE_MODELS.get(key.lower(), (key,))
            for candidate in candidates:
                if candidate not in resolved:
                    resolved.append(candidate)

    return resolved


def extract_metrics(eval_results: list[Any], tasks: Optional[str] = None) -> dict[str, float]:
    """Extract numeric task/metric scores from cli_evaluate output."""
    if not eval_results or eval_results[0] is None:
        return {}

    raw_results = eval_results[0].get("results", {})
    allowed_tasks = (
        {t.strip() for t in tasks.split(",") if t.strip()} if tasks else None
    )

    metrics: dict[str, float] = {}
    for task_name, task_results in raw_results.items():
        if allowed_tasks is not None and task_name not in allowed_tasks:
            continue
        if not isinstance(task_results, dict):
            continue
        for metric_name, value in task_results.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                clean_metric = metric_name.split(",")[0].strip()
                if clean_metric == "alias":
                    continue
                metrics[f"{task_name}/{clean_metric}"] = float(value)
    return metrics


def format_comparison_table(
    rows: list[dict[str, Any]],
    metric_keys: list[str],
) -> str:
    """Format model evaluation results into a readable side-by-side table."""
    if not rows:
        return "No models evaluated."

    headers = ["Model", *metric_keys, "Status"]
    table_rows: list[list[str]] = []
    for row in rows:
        metrics = row.get("metrics", {})
        status = row.get("status", "ok")
        formatted_vals = [
            f"{metrics[k]:.4f}" if k in metrics else "-" for k in metric_keys
        ]
        table_rows.append([row["model"], *formatted_vals, status])

    col_widths = [
        max(len(headers[i]), *(len(r[i]) for r in table_rows))
        for i in range(len(headers))
    ]

    def _fmt_line(cells: list[str]) -> str:
        padded = [
            cells[0].ljust(col_widths[0]),
            *[cells[i].rjust(col_widths[i]) for i in range(1, len(cells) - 1)],
            cells[-1].ljust(col_widths[-1]),
        ]
        return "| " + " | ".join(padded) + " |"

    sep = "|-" + "-|-".join("-" * w for w in col_widths) + "-|"
    lines = [_fmt_line(headers), sep, *(_fmt_line(r) for r in table_rows)]
    return "\n".join(lines)


def save_comparison_outputs(
    rows: list[dict[str, Any]],
    metric_keys: list[str],
    output_dir: str,
    tasks: str,
) -> tuple[str, str]:
    """Save comparison results as JSON and CSV."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sanitized_tasks = tasks.replace(",", "_").replace("/", "_")

    json_path = os.path.join(output_dir, f"comparison_{sanitized_tasks}_{timestamp}.json")
    csv_path = os.path.join(output_dir, f"comparison_{sanitized_tasks}_{timestamp}.csv")

    with open(json_path, "w") as f:
        json.dump(
            {"tasks": tasks, "metrics": metric_keys, "results": rows},
            f,
            indent=2,
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *metric_keys, "status"])
        for row in rows:
            metrics = row.get("metrics", {})
            writer.writerow(
                [
                    row["model"],
                    *[metrics.get(k, "") for k in metric_keys],
                    row.get("status", "ok"),
                ]
            )

    return json_path, csv_path


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compare_models(
    model_ids: list[str],
    tasks: str = "mmstar",
    batch_size: int = 64,
    limit: Optional[float] = None,
    device: Optional[str] = None,
    output_dir: str = "eval_results/comparisons",
    continue_on_error: bool = True,
    cli_evaluate_fn=None,
) -> list[dict[str, Any]]:
    """Evaluate a list of models on the same lmms-eval tasks and print a comparison table."""
    if cli_evaluate_fn is None:
        try:
            from evaluation import cli_evaluate as cli_evaluate_fn
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"Missing evaluation dependency ({exc.name}). "
                "Install lmms-eval first:\n"
                "  uv pip install git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git"
            ) from exc

    target_device = device or _default_device()
    rows: list[dict[str, Any]] = []
    metric_keys: list[str] = []

    for model_id in model_ids:
        print(f"\n=== Evaluating: {model_id} (tasks={tasks}, device={target_device}) ===")
        eval_args = argparse.Namespace(
            model=model_id,
            tasks=tasks,
            batch_size=batch_size,
            limit=limit,
            device=target_device,
            output_path=output_dir,
            no_log_wandb=True,
        )
        try:
            eval_results = cli_evaluate_fn(eval_args)
            metrics = extract_metrics(eval_results, tasks=tasks)
            for k in metrics:
                if k not in metric_keys:
                    metric_keys.append(k)
            rows.append({"model": model_id, "metrics": metrics, "status": "ok"})
        except Exception as exc:
            if not continue_on_error:
                raise
            print(f"Evaluation failed for {model_id}: {exc}")
            rows.append({"model": model_id, "metrics": {}, "status": f"error: {exc}"})
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\n=== Model Comparison ===")
    print(format_comparison_table(rows, metric_keys))

    json_path, csv_path = save_comparison_outputs(rows, metric_keys, output_dir, tasks)
    print(f"\nSaved comparison results to:\n  {json_path}\n  {csv_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate and compare multiple nanoVLM models (experiments + baselines) using lmms-eval."
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="HuggingFace repo IDs or local checkpoint paths to evaluate.",
    )
    parser.add_argument(
        "--baselines",
        type=str,
        default=None,
        help=(
            "Baseline models to include alongside your models. "
            "Supports '222m' (lusxvr/nanoVLM-230M-8k), '460m' (lusxvr/nanoVLM-460M-8k), "
            "'all', or comma-separated HF repo IDs."
        ),
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="mmstar",
        help="Comma-separated lmms-eval tasks (e.g. 'mmstar,mmmu,ocrbench').",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for lmms-eval.",
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        help="Limit number (or fraction < 1) of examples per task.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run evaluation on (defaults to cuda if available, else mps/cpu).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="eval_results/comparisons",
        help="Directory to write comparison JSON and CSV files.",
    )
    parser.add_argument(
        "--fail_fast",
        action="store_true",
        help="Stop immediately if any model evaluation fails.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_ids = resolve_models(args.models, baselines=args.baselines)
    if not model_ids:
        raise SystemExit(
            "Provide at least one model repo/path or --baselines (e.g. `python compare_models.py your-user/nanoVLM --baselines 222m`)."
        )
    compare_models(
        model_ids=model_ids,
        tasks=args.tasks,
        batch_size=args.batch_size,
        limit=args.limit,
        device=args.device,
        output_dir=args.output_dir,
        continue_on_error=not args.fail_fast,
    )


if __name__ == "__main__":
    main()
