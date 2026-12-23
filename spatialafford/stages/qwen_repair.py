"""Final fallback: close the thinking block and request the direct JSON answer."""

from spatialafford.randomness import base_seed, seed_everything

import argparse, json, shutil, time, re, math, os
from PIL import Image
from .common import CFG, ROOT, runtime, atomic
from . import ground as g

WORK = runtime("qwen")
g.ROOT = ROOT
g.CACHE = WORK / "model_cache/qwen"
q = g.qwen_functions()


def valid(d):
    if d.get("parse_valid"):
        return True
    r = d["response"]
    a = r.rsplit("</think>", 1)[1] if "</think>" in r else r
    return (
        q["_extract_valid_boxes_from_obj"](
            q["_parse_json_loose"](a),
            d["image_size"][0],
            d["image_size"][1],
            "interactable part to " + d["text"],
            0,
        )
        is not None
    )


def recover_complete_prediction(d):
    if valid(d):
        return False
    raw = d["response"]
    answer = raw.rsplit("</think>", 1)[1] if "</think>" in raw else raw
    parsed = q["_parse_json_loose"](answer)
    complete = []
    if parsed is None and '"boxes"' in answer:
        for item in re.findall(r'\{[^{}]*"box"\s*:\s*\[[^\]]*\][^{}]*\}', answer):
            try:
                complete.append(json.loads(item))
            except json.JSONDecodeError:
                pass
    recovered = (
        q["_extract_valid_boxes_from_obj"](
            {"boxes": complete},
            d["image_size"][0],
            d["image_size"][1],
            "interactable part to " + d["text"],
            0,
        )
        if complete
        else None
    )
    if recovered is not None:
        d.update(
            boxes=recovered,
            raw_parse_valid=False,
            parse_valid=True,
            parser_recovery={
                "kind": "complete_box_objects_from_truncated_JSON",
                "count": len(complete),
            },
        )
        return True
    boxes = parsed.get("boxes") if isinstance(parsed, dict) else None
    if isinstance(boxes, list) and boxes:

        def unusable(item):
            value = item.get("box") if isinstance(item, dict) else None
            if not isinstance(value, (list, tuple)) or len(value) != 4:
                return False
            try:
                x1, y1, x2, y2 = map(float, value)
            except (TypeError, ValueError):
                return False
            return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and (
                x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0
            )

        if all(unusable(item) for item in boxes):
            d.update(
                boxes=[],
                raw_parse_valid=False,
                parse_valid=True,
                parser_recovery={
                    "kind": "all_complete_boxes_outside_or_degenerate",
                    "count": len(boxes),
                },
            )
            return True
    return False


def main():
    seed_everything(include_torch=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen"], required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--max-num-seqs", type=int,
                    default=int(os.environ.get("SPATIALAFFORD_QWEN_MAX_NUM_SEQS", "32")))
    a = ap.parse_args()
    concurrency = CFG.get("inference", {}).get("max_num_seqs", {}).get("qwen", a.max_num_seqs)
    gpu_memory_utilization = 0.90
    tuning = ROOT / "logs" / "qwen" / "grounding_concurrency.json"
    if tuning.is_file():
        override = json.loads(tuning.read_text())
        concurrency = override.get("max_num_seqs", concurrency)
        gpu_memory_utilization = override.get("gpu_memory_utilization", gpu_memory_utilization)
    if concurrency < 1:
        ap.error("--max-num-seqs must be positive")
    scenes = set(json.loads((ROOT / "shards.json").read_text())["shards"][a.shard])
    root = (WORK / "generated/qwen").resolve()
    tasks = []
    for p in root.glob("*.json"):
        d = json.loads(p.read_text())
        if d["scene"] in scenes:
            if recover_complete_prediction(d):
                atomic(p, d)
                print("PARSED_RESPONSE_RECOVERED", d["key"], d["parser_recovery"], flush=True)
            if not valid(d):
                tasks.append((p, d))
    if not tasks:
        (ROOT / "logs/qwen" / f"repair_qwen_direct_shard{a.shard}.json").write_text(
            json.dumps({"shard": a.shard, "requested": 0, "failed": []})
        )
        print("NO_DIRECT_REPAIRS", a.shard)
        return
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    model = WORK / "model_cache/qwen/models/qwen"
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    llm = LLM(
        model=str(model),
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=8192,
        max_num_seqs=concurrency,
        enforce_eager=True,
        enable_prefix_caching=True,
        seed=base_seed(),
        limit_mm_per_prompt={"image": 1},
        mm_processor_cache_gb=0,
    )
    sampling = SamplingParams(seed=base_seed(), temperature=0, max_tokens=512)
    print("VLLM_REPAIR_CONCURRENCY", a.shard, concurrency, flush=True)
    backup = WORK / "generated/qwen_pre_direct_repair"
    backup.mkdir(parents=True, exist_ok=True)
    failed = []
    start = time.time()
    for off in range(0, len(tasks), concurrency):
        batch = tasks[off : off + concurrency]
        req = []
        for _, d in batch:
            text = q["_qwen_prompt_boxes"]("interactable part to " + d["text"])
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            # Thinking checkpoint templates end with an open <think>. Closing it
            # emulates the server's disable-thinking chat-template option.
            prompt = prompt + "</think>\n" if prompt.rstrip().endswith("<think>") else prompt
            req.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": {"image": Image.open(d["saved_image"]).convert("RGB")},
                }
            )
        resp = [x.outputs[0].text for x in llm.generate(req, sampling, use_tqdm=False)]
        for (p, d), text in zip(batch, resp):
            shutil.copyfile(p, backup / p.name)
            g.save(d, "qwen", text, 4, q, "generated")
            new = json.loads(p.read_text())
            new["repair"] = {
                "kind": "direct_json_after_closed_think",
                "max_tokens": 512,
                "repaired_at": time.time(),
            }
            recover_complete_prediction(new)
            atomic(p, new)
            failed += [] if valid(new) else [new["key"]]
        print("DIRECT_REPAIR_PROGRESS", a.shard, min(off + concurrency, len(tasks)), len(tasks), flush=True)
    report = {
        "shard": a.shard,
        "requested": len(tasks),
        "failed": failed,
        "seconds": time.time() - start,
    }
    (ROOT / "logs/qwen" / f"repair_qwen_direct_shard{a.shard}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} direct repairs failed")


if __name__ == "__main__":
    main()
