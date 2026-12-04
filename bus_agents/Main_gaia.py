# batch_run_gaia.py
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import datasets
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from tqdm import tqdm

from bus_agents.deep_research import run_multi_agent_system

load_dotenv()

_APPEND_LOCK = threading.Lock()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--run-name", type=str, default="busma-gaia-4")
    p.add_argument("--set-to-run", type=str, default="validation", choices=["validation", "test"])
    p.add_argument("--use-raw-dataset", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--year", type=str, default="2023")
    p.add_argument("--original-tools", action="store_true", help="Use the historical worker tool lists.")
    return p.parse_args()


def _ensure_gaia_local(use_raw: bool) -> Path:
    local_dir = Path("data/gaia").resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    repo_id = "gaia-benchmark/GAIA" if use_raw else "smolagents/GAIA-annotated"
    dst = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=os.getenv("HF_TOKEN"),
        ignore_patterns=[".gitattributes", "README.md"],
    )
    base = Path(dst).resolve()
    print(f"[GAIA] downloaded to: {base}")
    return base


def load_gaia_dataset(use_raw_dataset: bool, set_to_run: str, year: str) -> datasets.Dataset:
    base = _ensure_gaia_local(use_raw_dataset)
    gaia_py = base / "GAIA.py"
    if not gaia_py.exists():
        raise FileNotFoundError(f"GAIA.py not found at: {gaia_py}")

    dataset_name = f"{year}_all"
    ds = datasets.load_dataset(str(gaia_py), name=dataset_name, split=set_to_run, trust_remote_code=True)
    ds = ds.rename_columns({"Question": "question", "Final answer": "true_answer", "Level": "task"})

    def _abs_path(row):
        fn = (row.get("file_name") or "").strip()
        if fn:
            row["file_name"] = str((base / year / set_to_run / fn).resolve())
        else:
            row["file_name"] = None
        return row

    return ds.map(_abs_path)


def _append_jsonl(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False)
    with _APPEND_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _load_done_questions(path: Path) -> set:
    done = set()
    if not path.exists():
        return done
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = rec.get("task_id") or rec.get("question")
                if key:
                    done.add(str(key))
    except Exception:
        pass
    return done


def _augment_question(q: str, file_name: Optional[str]) -> str:
    if file_name:
        return (
            f"{q}\n\n"
            f"You may need the attached resource located at this absolute path:\n"
            f"{file_name}\n"
            f"Use it if relevant to derive the final answer."
        )
    return q


def _maybe_image(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    ext = Path(path).suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"} and Path(path).exists():
        return path
    return None


def answer_one(example: Dict, debug: bool, original_tools: bool = False) -> Dict:
    q = str(example.get("question", "")).strip()
    file_name = example.get("file_name") or ""
    aug_q = _augment_question(q, file_name if file_name else None)
    img_path = _maybe_image(file_name)

    start = datetime.now().isoformat(timespec="seconds")
    err = None
    pred = ""
    try:
        pred = run_multi_agent_system(aug_q, image_path=img_path, debug_mode=debug, original_tools=original_tools)
    except Exception as e:
        err = repr(e)
    end = datetime.now().isoformat(timespec="seconds")

    return {
        "task_id": example.get("task_id"),
        "question": q,
        "file_name": file_name or None,
        "prediction": pred,
        "true_answer": example.get("true_answer"),
        "task": example.get("task"),
        "error": err,
        "start_time": start,
        "end_time": end,
    }


def main():
    args = parse_args()

    eval_ds = load_gaia_dataset(args.use_raw_dataset, args.set_to_run, args.year)
    answers_file = Path(f"output/{args.set_to_run}/{args.run_name}.jsonl")
    done = _load_done_questions(answers_file)

    to_run: List[Dict] = []
    for rec in eval_ds.to_list():
        key = rec.get("task_id") or rec.get("question")
        if key is None or str(key) not in done:
            to_run.append(rec)

    if not to_run:
        print("No pending items.")
        return

    with ThreadPoolExecutor(max_workers=args.concurrency) as exe:
        futures = [exe.submit(answer_one, ex, args.debug, args.original_tools) for ex in to_run]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            res = fut.result()
            out = {
                "task_id": res["task_id"],
                "question": res["question"],
                "file_name": res["file_name"],
                "prediction": res["prediction"],
                "true_answer": res["true_answer"],
                "task": res["task"],
                "error": res["error"],
                "start_time": res["start_time"],
                "end_time": res["end_time"],
            }
            _append_jsonl(answers_file, out)

    print("All tasks processed.")


if __name__ == "__main__":
    main()
