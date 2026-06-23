#!/usr/bin/env python3
"""Prepare local robotics benchmark JSON files as VLMEvalKit TSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


DEFAULT_ROOT = Path("/storage/dataset/VLM")
DEFAULT_LMU = DEFAULT_ROOT / "LMUData"


def write_tsv(rows: list[dict], path: Path, smoke: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    if smoke > 0:
        smoke_path = path.with_name(path.stem + "_SMOKE.tsv")
        pd.DataFrame(rows[:smoke]).to_csv(smoke_path, sep="\t", index=False)
        print(f"wrote {smoke_path} rows={min(len(rows), smoke)}")
    print(f"wrote {path} rows={len(rows)}")


def option_map(options: list[str]) -> dict[str, str]:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return {letters[i]: value for i, value in enumerate(options[: len(letters)])}


def prepare_egoplan(root: Path) -> list[dict]:
    src = root / "EgoPlan-Bench2" / "EgoPlan-Bench2.json"
    with src.open(encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for i, item in enumerate(data):
        row = {
            "index": i,
            "question": (
                f"Domain: {item.get('domain', '')}\n"
                f"Scenario: {item.get('scenario', '')}\n"
                f"Task goal: {item.get('task_goal', '')}\n"
                "Given the current task progress, which action should be done next?"
            ),
            "answer": str(item.get("golden_choice_idx", "")).strip().upper(),
            "category": item.get("scenario", ""),
            "sample_id": item.get("sample_id", ""),
        }
        for letter, key in zip("ABCD", ["choice_a", "choice_b", "choice_c", "choice_d"]):
            row[letter] = item.get(key, "")
        progress = item.get("task_progress_metadata") or []
        if progress:
            row["hint"] = "Task progress: " + "; ".join(
                str(step.get("narration_text", "")).strip() for step in progress if step.get("narration_text")
            )
        rows.append(row)
    return rows


def iter_json_files(root: Path):
    for path in sorted(root.rglob("questions.json")):
        if path.is_file():
            yield path


def resolve_robobench_image(root: Path, item: dict) -> str | None:
    unique_id = str(item.get("unique_id", ""))
    image_urls = item.get("image_urls") or []
    paths = []
    for url in image_urls:
        rel = Path(unique_id) / str(url)
        candidate = root / rel
        if candidate.exists():
            paths.append(str(candidate))
    if paths:
        return json.dumps(paths, ensure_ascii=False) if len(paths) > 1 else paths[0]
    return None


def prepare_robobench_mcq(root: Path) -> list[dict]:
    base = root / "RoboBench"
    rows = []
    for path in iter_json_files(base):
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            options = item.get("options")
            answer = str(item.get("gt_answer", "")).strip().upper()
            if not isinstance(options, list) or len(options) < 2 or not answer:
                continue
            image_path = resolve_robobench_image(base, item)
            if image_path is None:
                continue
            row = {
                "index": len(rows),
                "question": item.get("question", ""),
                "answer": answer,
                "image_path": image_path,
                "category": "/".join(item.get("task_type", [])),
                "input_type": item.get("input_type", ""),
                "unique_id": item.get("unique_id", ""),
            }
            row.update(option_map(options))
            rows.append(row)
    return rows


def prepare_sharerobot_trajectory(root: Path) -> list[dict]:
    src = root / "ShareRobot" / "trajectory" / "trajectory.json"
    with src.open(encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for item in data:
        rel_image = item.get("image_path", "")
        candidates = [
            root / "ShareRobot" / "trajectory" / rel_image,
            root / "ShareRobot" / rel_image,
        ]
        image_path = next((str(p) for p in candidates if p.exists()), "")
        rows.append(
            {
                "index": len(rows),
                "question": (
                    "Predict a plausible end-effector trajectory for the robot task. "
                    "Return only a JSON array of [x, y] points in pixel coordinates."
                    f"\nInstruction: {item.get('instruction', '')}"
                ),
                "answer": json.dumps(item.get("trajectory", []), ensure_ascii=False),
                "image_path": image_path,
                "instruction": item.get("instruction", ""),
                "original_dataset": (item.get("meta_data") or {}).get("original_dataset", ""),
                "width": (item.get("meta_data") or {}).get("original_width", ""),
                "height": (item.get("meta_data") or {}).get("original_height", ""),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_LMU)
    parser.add_argument("--smoke", type=int, default=5)
    args = parser.parse_args()

    jobs = {
        "EgoPlan-Bench2": prepare_egoplan(args.root),
        "RoboBench-MCQ": prepare_robobench_mcq(args.root),
        "ShareRobot-Trajectory": prepare_sharerobot_trajectory(args.root),
    }
    for name, rows in jobs.items():
        if not rows:
            print(f"warning: {name} produced no rows")
            continue
        write_tsv(rows, args.out / f"{name}.tsv", args.smoke)

    # MVBench already has a native VLMEvalKit converter. If a valid local snapshot
    # exists, run.py will create/read its TSV through vlmeval.dataset.mvbench.
    mvbench_cache = args.root / "huggingface" / "hub" / "datasets--OpenGVLab--MVBench" / "snapshots"
    if not mvbench_cache.exists():
        print(f"warning: MVBench snapshot directory not found: {mvbench_cache}")


if __name__ == "__main__":
    main()
