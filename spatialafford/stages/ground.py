"""Fresh model inference on frozen images, sharded across the configured GPUs."""

from spatialafford.randomness import base_seed, seed_everything

import argparse
import hashlib
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .common import CFG, ROOT, runtime, NUM_SHARDS
from .image_hash import rgb_sha256 as cached_rgb_sha256

CACHE = (
    runtime(os.environ["SPATIALAFFORD_MODEL"]) / "model_cache" / os.environ["SPATIALAFFORD_MODEL"]
)
def qwen_functions():
    from spatialafford.models import qwen_prompts

    return vars(qwen_prompts)


def tasks_for(shard, model):
    initial_done = (ROOT / "logs" / model / "hro_dbscan_complete.json").exists()
    tuning = ROOT / "logs" / model / "grounding_concurrency.json"
    dynamic_rebalance = (
        model == "qwen"
        and tuning.is_file()
        and json.loads(tuning.read_text()).get("dynamic_rebalance", False)
    )
    tasks = []
    generated = (CACHE / "generated" / model).resolve()
    fixed_inputs = Path(
        os.environ.get("SPATIALAFFORD_FIXED_INPUTS_OVERRIDE", str(CACHE / "fixed_inputs"))
    )
    for p in fixed_inputs.glob("*/summary.json"):
        for row in json.loads(p.read_text())["rows"]:
            for fr in row["rows"]:
                if bool(fr.get("is_appended_frame")) != initial_done:
                    continue
                key = f"{p.parent.name}_{row['desc_id']}_{int(fr['rank']):02d}"
                if (
                    not dynamic_rebalance
                    and
                    int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % NUM_SHARDS
                    != shard
                ):
                    continue
                task = {
                    "key": key,
                    "scene": p.parent.name,
                    "desc_id": row["desc_id"],
                    "text": row["text"],
                    **fr,
                }
                path = generated / (key + ".json")
                if path.exists():
                    rec = json.loads(path.read_text())
                    prompt = (
                        qwen_functions()["_qwen_prompt_boxes"](
                            "interactable part to " + task["text"]
                        )
                        if model == "qwen"
                        else "Points to all the interactable part in order to " + task["text"]
                    )
                    if (
                        os.environ.get("SPATIALAFFORD_TRUST_GENERATED_WITHIN_RUN") == "1"
                        and rec.get("model") == model
                        and rec.get("prompt") == prompt
                        and rec.get("saved_image") == task["saved_image"]
                        and rec.get("image_rgb_sha256")
                    ):
                        continue
                    sha = cached_rgb_sha256(task["saved_image"])
                    if (
                        rec.get("model") != model
                        or rec.get("prompt") != prompt
                        or rec.get("image_rgb_sha256") != sha
                    ):
                        raise RuntimeError("Changed cached model input " + key)
                    continue
                tasks.append(task)
    tasks = sorted(tasks, key=lambda t: t["key"])
    # Once a few static shards finish, split only the remaining missing
    # records evenly over all cards. This keeps output keys and model inputs
    # unchanged, while avoiding idle GPUs near the tail of a stage.
    if dynamic_rebalance:
        owned = tasks[shard::NUM_SHARDS]
        print("DYNAMIC_TASK_REBALANCE", model, shard, len(tasks), len(owned), flush=True)
        return owned
    return tasks


def build_record(task, model, text, attempt, qf, w, h, image_sha):
    """Validate a response and build its record; the image need not be decoded."""
    rec = {
        **task,
        "model": model,
        "response": text,
        "attempt": attempt,
        "image_size": [w, h],
        "image_rgb_sha256": image_sha,
    }
    valid = False
    if model == "qwen":
        obj = qf["_parse_json_loose"](text)
        boxes = qf["_extract_valid_boxes_from_obj"](
            obj, w, h, "interactable part to " + task["text"], 0
        )
        valid = boxes is not None
        rec["raw_parse_valid"] = valid
        rec["raw_boxes"] = boxes or []
        if "</think>" in text:
            final = qf["_extract_valid_boxes_from_obj"](
                qf["_parse_json_loose"](text.rsplit("</think>", 1)[1]),
                w,
                h,
                "interactable part to " + task["text"],
                0,
            )
            if final is not None:
                boxes = final
                valid = True
                rec["final_answer_parse_used"] = True
        rec["boxes"] = boxes or []
        rec["prompt"] = qf["_qwen_prompt_boxes"]("interactable part to " + task["text"])
    else:
        rec["prompt"] = "Points to all the interactable part in order to " + task["text"]
        valid = bool(re.search(r'x\d*="[\d.]+"\s+y\d*="[\d.]+"', text))
        if model == "molmo2":
            valid = valid or bool(re.search(r'coords="[\d\s:;,.]+"', text))
        rec["explicit_abstention"] = bool(
            re.search(
                r"\b(?:none|no (?:visible |interactable )?(?:part|point|object|target)|not visible|cannot (?:see|find))\b",
                text,
                re.I,
            )
        )
        valid = valid or rec["explicit_abstention"]
    rec["parse_valid"] = valid
    return rec, valid


def save(task, model, text, attempt, qf, folder="generated"):
    image = Image.open(task["saved_image"]).convert("RGB")
    w, h = image.size
    rec, valid = build_record(
        task,
        model,
        text,
        attempt,
        qf,
        w,
        h,
        hashlib.sha256(np.asarray(image).tobytes()).hexdigest(),
    )
    out = (CACHE / folder / model).resolve() / (task["key"] + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(out)
    return valid


def main():
    seed_everything(include_torch=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "molmo", "molmo2"], required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--batch", type=int, default=int(os.environ.get("QWEN_REQUEST_BATCH", "256")))
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int,
                    default=int(os.environ.get("SPATIALAFFORD_QWEN_MAX_NUM_SEQS", "32")))
    a = ap.parse_args()
    a.max_num_seqs = CFG.get("inference", {}).get("max_num_seqs", {}).get(a.model, a.max_num_seqs)
    if a.model == "qwen":
        # Apply a run-local override when the next worker starts, without
        # changing the frozen config or interrupting the active GPU batch.
        tuning = ROOT / "logs" / "qwen" / "grounding_concurrency.json"
        if tuning.is_file():
            override = json.loads(tuning.read_text())
            a.max_num_seqs = override.get("max_num_seqs", a.max_num_seqs)
            a.gpu_memory_utilization = override.get(
                "gpu_memory_utilization", a.gpu_memory_utilization
            )
    if type(a.max_num_seqs) is not int or a.max_num_seqs < 1:
        ap.error("--max-num-seqs must be positive")
    tasks = tasks_for(a.shard, a.model)
    configured_batch = CFG.get("inference", {}).get("grounding_batch_size", {}).get(a.model)
    if configured_batch is not None:
        a.batch = min(a.batch, int(configured_batch))
    tuning_batch = ROOT / "logs" / a.model / "grounding_concurrency.json"
    if tuning_batch.is_file():
        override = json.loads(tuning_batch.read_text())
        if "batch" in override:
            a.batch = max(1, int(override["batch"]))
    if not tasks:
        return
    qf = qwen_functions()
    started = time.time()
    if a.model == "molmo":
        from spatialafford.models.molmo_hf_batch import MolmoHFBatch

        backend = MolmoHFBatch(CACHE / "models/molmo")
        infer = backend.infer
        a.batch = min(a.batch, 8)
    elif a.model == "molmo2":
        from transformers import AutoProcessor, AutoModelForImageTextToText
        import torch

        processor = AutoProcessor.from_pretrained(
            (CACHE / "models/molmo2").resolve(), trust_remote_code=True
        )
        processor.tokenizer.padding_side = "left"
        model = (
            AutoModelForImageTextToText.from_pretrained(
                (CACHE / "models/molmo2").resolve(),
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        from spatialafford.models.molmo2_inputs import prepare_inputs

        def infer(batch):
            inputs, width, _, _ = prepare_inputs(processor, batch, "generate")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
            return processor.tokenizer.batch_decode(ids[:, width:], skip_special_tokens=True)

        a.batch = min(a.batch, 8)
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoProcessor

        llm = LLM(
            model=str(CACHE / "models" / a.model),
            trust_remote_code=True,
            dtype="bfloat16",
            gpu_memory_utilization=a.gpu_memory_utilization,
            max_model_len=16384 if a.model == "qwen" else 4096,
            max_num_seqs=a.max_num_seqs,
            enforce_eager=os.environ.get("QWEN_CUDA_GRAPH", "0") != "1",
            enable_prefix_caching=True,
            seed=base_seed(),
            limit_mm_per_prompt={"image": 1},
            mm_processor_cache_gb=0,
        )
        processor = AutoProcessor.from_pretrained(
            CACHE / "models" / a.model, trust_remote_code=True
        )
        print("VLLM_REQUEST_CONCURRENCY", a.model, a.shard, a.max_num_seqs, flush=True)

        def qwen_sampling(tokens):
            return SamplingParams(
                seed=base_seed(),
                temperature=0.0,
                top_p=0.8,
                top_k=20,
                presence_penalty=1.5,
                max_tokens=tokens,
            )

        sampling = (
            qwen_sampling(8000)
            if a.model == "qwen"
            else SamplingParams(seed=base_seed(), temperature=0.0, max_tokens=200)
        )

        def infer(batch):
            requests = []
            for task in batch:
                if a.model == "qwen":
                    text = qf["_qwen_prompt_boxes"]("interactable part to " + task["text"])
                    prompt = processor.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": [{"type": "image"}, {"type": "text", "text": text}],
                            }
                        ],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                else:
                    text = "Points to all the interactable part in order to " + task["text"]
                    # vLLM's Molmo processor adds the role template itself.
                    prompt = text
                requests.append(
                    {
                        "prompt": prompt,
                        "multi_modal_data": {
                            "image": Image.open(task["saved_image"]).convert("RGB")
                        },
                    }
                )
            return [r.outputs[0].text for r in llm.generate(requests, sampling, use_tqdm=False)]

    start = 0
    while True:
        if start >= len(tasks):
            break
        pending = tasks[start : start + a.batch]
        if not pending:
            raise RuntimeError("Empty inference batch despite pending tasks")
        while True:
            try:
                responses = infer(pending)
                break
            except Exception as error:
                import torch

                if (
                    a.model != "molmo2"
                    or not isinstance(error, torch.OutOfMemoryError)
                    or len(pending) < 2
                ):
                    raise
                a.batch = max(1, len(pending) // 2)
                print("MOLMO2_RETRY_SMALLER_BATCH", a.batch, flush=True)
            # Drop the failed call's traceback before reclaiming its tensors.
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            pending = pending[: a.batch]
        if len(responses) != len(pending):
            raise RuntimeError("Inference output count differs from input count")
        invalid = []
        for task, response in zip(pending, responses):
            if not save(task, a.model, response, 1, qf):
                invalid.append(task)
        pending = invalid
        print(
            "PROGRESS",
            a.model,
            a.shard,
            min(start + a.batch, len(tasks)),
            len(tasks),
            "seconds",
            round(time.time() - started, 1),
            "invalid",
            len(pending),
            flush=True,
        )
        start += a.batch
    print("GENERATE_COMPLETE", a.model, a.shard, time.time() - started, flush=True)


if __name__ == "__main__":
    main()
