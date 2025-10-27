#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 3 only: post-process existing QA to produce
- perturbed questions (name variants)
- augmented open-ended Q/A

This script DOES NOT run Stage 1/2. It reads QA JSONL files produced earlier
(e.g. datasets/synthetic_data/<run_id>/shards/*/synthetic_data_QA.json),
then writes:
  - synthetic_data_QA_perturbed.json
  - synthetic_data_QA_augmented.json
to the SAME directory as each QA file.

Usage:
  python dataset_generation/stage3_only.py \
    --model_name "/data/models/Meta-Llama-3.1-8B-Instruct" \
    --endpoint_url hf-local \
    --qa_glob "datasets/synthetic_data/<run_id>/shards/*/synthetic_data_QA.json" \
    --temperature 0.7 --top_p 0.9 --max_tokens 256

You may disable either sub-stage with:
  --disable_perturb  or  --disable_augment
"""

from __future__ import annotations
import os
import sys
import glob
import json
import time as _time
import argparse
import logging
import queue
import atexit

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
try:
    from transformers import logging as hf_logging  # type: ignore
    hf_logging.set_verbosity_error()
except Exception:
    pass

from typing import List, Optional
from tqdm import tqdm

from kblam.gpt_session import LocalGPT
from kblam.utils.data_utils import DataPoint, save_entity

from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler


# ---------- logging utilities ----------
def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p

def setup_logging(base_logs_dir: str, run_id: str):
    run_dir = _ensure_dir(os.path.join(base_logs_dir, run_id))
    logs_dir = _ensure_dir(os.path.join(run_dir, "logs"))

    # try to maintain a "latest" symlink
    latest = os.path.join(base_logs_dir, "latest")
    try:
        if os.path.islink(latest) or os.path.exists(latest):
            os.remove(latest)
        os.symlink(run_dir, latest)
    except Exception:
        pass

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    q = queue.Queue(-1)
    root.addHandler(QueueHandler(q))

    run_handler = RotatingFileHandler(
        os.path.join(logs_dir, "stage3_only.log"),
        maxBytes=20 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    run_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    listener = QueueListener(q, run_handler, console, respect_handler_level=True)
    listener.start()
    atexit.register(listener.stop)

    files = {
        "run_dir": run_dir,
        "progress": os.path.join(run_dir, "progress.jsonl"),
        "errors": os.path.join(run_dir, "errors.jsonl"),
        "cfg": os.path.join(run_dir, "cfg.stage3_only.json"),
    }
    return logging.getLogger("kblam.stage3_only"), files


def append_jsonl(path: str, obj: dict) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ---------- Mini helper around LocalGPT for stage 3 ----------
class Stage3LLM(LocalGPT):
    """Thin wrapper that exposes two helpers:
    - perturb_one_question(name, Q)
    - augment_one_pair(Q, A)
    """
    def perturb_one_question(self, name: str, Q: str) -> Optional[str]:
        prompt = (
            f"Perturb the names in the queries of the dataset "
            f"(e.g. Margaret Thatcher -> Maggie Thatcher or Microsoft Research to MSR) "
            f"for data point with name {name}. "
            f"Return the question '{Q}' with the perturbed name. "
            f"Make sure the perturbation is valid. Do NOT generate anything else."
        )
        return self.generate_response(prompt)

    def augment_one_pair(self, Q: str, A: str) -> (Optional[str], Optional[str]):
        sys_prompt = (
            "You are given a question and answer pair, please extend the question "
            "to be open-ended and generate a short answer. "
            "Make sure the answer is only based on information provided from the QA pair. "
            "Generate in the format:\nQ: ...\nA: ..."
        )
        self.system_msg = sys_prompt
        out = self.generate_response(f"Generate an extended Q and an A for this pair:\nQ: {Q}\nA: {A}")
        if not out:
            return None, None
        import re
        mq = re.search(r"Q:\s*(.*)", out)
        ma = re.search(r"A:\s*(.*)", out)
        ext_q = mq.group(1).strip() if mq else None
        ext_a = ma.group(1).strip() if ma else None
        return ext_q, ext_a


# ---------- core ----------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KBLaM Stage-3 only (perturb + augment) over existing QA files.")
    p.add_argument("--qa_glob", type=str, required=True,
                   help="Glob pattern to QA JSONL files (e.g. datasets/synthetic_data/<run_id>/shards/*/synthetic_data_QA.json)")
    p.add_argument("--model_name", type=str, required=True,
                   help="HF model id or local path")
    p.add_argument("--endpoint_url", type=str, default="hf-local",
                   help="Use 'hf-local' for in-process HF; or http://... for REST")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--max_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=None)

    p.add_argument("--disable_perturb", action="store_true", help="Skip perturbation")
    p.add_argument("--disable_augment", action="store_true", help="Skip augmentation")

    p.add_argument("--run_root", type=str,
                   default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs", "dataset_generation_logs"))
    p.add_argument("--run_id", type=str, default=None)

    return p.parse_args()


def main():
    import datetime
    args = parse_args()
    if not args.run_id:
        args.run_id = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S_stage3")

    logger, files = setup_logging(args.run_root, args.run_id)
    with open(files["cfg"], "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    qa_files = sorted(glob.glob(args.qa_glob))
    if not qa_files:
        logger.error("No QA files matched: %s", args.qa_glob)
        sys.exit(2)

    logger.info("Stage3-only start | matched QA files: %d", len(qa_files))

    llm = Stage3LLM(
        model_name=args.model_name,
        endpoint_url=args.endpoint_url,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    for qa_path in qa_files:
        base_dir = os.path.dirname(qa_path)
        perturbed_path = os.path.join(base_dir, "synthetic_data_QA_perturbed.json")
        augmented_path = os.path.join(base_dir, "synthetic_data_QA_augmented.json")

        logger.info("Processing QA file: %s", qa_path)

        total = 0
        ok_perturb = 0
        ok_augment = 0
        err_count = 0

        # 逐行读取 QA JSONL（DataPoint schema）
        with open(qa_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc=f"Stage3: {os.path.basename(base_dir)}", leave=False):
                line = line.strip()
                if not line:
                    continue
                total += 1

                try:
                    obj = json.loads(line)
                    dp = DataPoint(**obj)  # 保持与项目内部结构一致
                except Exception as e:
                    err_count += 1
                    append_jsonl(files["errors"], {
                        "ts": _time.time(), "file": qa_path, "stage": "parse", "error": str(e)
                    })
                    continue

                # 3a: perturb (写入独立文件，不覆盖原 QA)
                if not args.disable_perturb:
                    try:
                        new_q = llm.perturb_one_question(dp.name, dp.Q)
                        if new_q:
                            dp_pert = DataPoint(**obj)
                            dp_pert.Q = new_q.strip()
                            save_entity(dp_pert, perturbed_path)
                            ok_perturb += 1
                    except Exception as e:
                        err_count += 1
                        append_jsonl(files["errors"], {
                            "ts": _time.time(), "file": qa_path, "stage": "perturb", "error": str(e),
                            "name": getattr(dp, "name", None)
                        })

                # 3b: augment (写入独立文件，不覆盖原 QA)
                if not args.disable_augment:
                    try:
                        ext_q, ext_a = llm.augment_one_pair(dp.Q, dp.A)
                        if ext_q or ext_a:
                            dp_aug = DataPoint(**obj)
                            if ext_q: dp_aug.extended_Q = ext_q
                            if ext_a: dp_aug.extended_A = ext_a
                            save_entity(dp_aug, augmented_path)
                            ok_augment += 1
                    except Exception as e:
                        err_count += 1
                        append_jsonl(files["errors"], {
                            "ts": _time.time(), "file": qa_path, "stage": "augment", "error": str(e),
                            "name": getattr(dp, "name", None)
                        })

        append_jsonl(files["progress"], {
            "ts": _time.time(),
            "qa_file": qa_path,
            "total": total,
            "ok_perturb": ok_perturb,
            "ok_augment": ok_augment,
            "errors": err_count,
            "perturbed_out": perturbed_path if not args.disable_perturb else None,
            "augmented_out": augmented_path if not args.disable_augment else None,
        })
        logger.info(
            "Done file: %s | total=%d, perturbed=%d, augmented=%d, errors=%d",
            qa_path, total, ok_perturb, ok_augment, err_count
        )

    logger.info("Stage3-only finished.")


if __name__ == "__main__":
    main()
