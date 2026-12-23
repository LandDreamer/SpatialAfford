"""Model-owned CVC checks on the unchanged shared geometric candidates."""

from spatialafford.randomness import base_seed, seed_everything

import argparse, json, os, time, types

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from PIL import Image
from .common import GEO, MODELS, NUM_SHARDS, ROOT, SCENES, atomic, initialize, runtime
from .image_hash import rgb_sha256


def helpers():
    from spatialafford.models import cvc_prompts

    return vars(cvc_prompts)


def tasks():
    h = helpers()
    out = []
    for p in sorted(GEO.glob("*.json")):
        if p.stem not in SCENES:
            continue
        for row in json.loads(p.read_text())["rows"]:
            for rank, fr in enumerate(row["picked"]["rows"][:100], 1):
                if not fr.get("locator_relation_satisfied", True):
                    continue
                views = h["_collect_track_verify_views"](
                    fr.get("merge_view") or {}, fr.get("relation_views_for_llm") or []
                )
                if not views:
                    raise RuntimeError("No CVC context views")
                key = f"{row['scene']}_{row['desc_id']}_{int(fr['track_idx'])}_{fr['merged_id']}"
                out.append(
                    {
                        "key": key,
                        "scene": row["scene"],
                        "desc_id": row["desc_id"],
                        "geometry_rank": rank,
                        "frame": fr,
                        "prompt": h["_build_track_verify_prompt"](row["text"], fr),
                        "images": [v["image_path"] for v in views],
                    }
                )
    if len({t["key"] for t in out}) != len(out):
        raise RuntimeError("Duplicate CVC candidate key")
    return out


def parse_response(response, h):
    parsed = h["_parse_llm_track_verify_response"](response)
    if parsed is not None and isinstance(parsed.get("match"), bool):
        return response, parsed, None
    candidate = response.strip()
    if candidate.startswith("{") and candidate.endswith('"'):
        try:
            complete = json.loads(candidate + "}")
        except (json.JSONDecodeError, ValueError):
            complete = None
        if (
            isinstance(complete, dict)
            and isinstance(complete.get("match"), bool)
            and isinstance(complete.get("confidence"), (int, float))
            and 0 <= complete["confidence"] <= 1
            and isinstance(complete.get("reason"), str)
        ):
            normalized = candidate + "}"
            repaired = h["_parse_llm_track_verify_response"](normalized)
            if repaired is not None:
                return (
                    normalized,
                    repaired,
                    {
                        "kind": "missing_final_object_brace",
                        "decision_changed": False,
                        "response_original": response,
                    },
                )
    import re

    match = re.search(r'"match"\s*:\s*(true|false)\b', response, re.I)
    confidence = re.search(r'"confidence"\s*:\s*([0-9]+(?:\.[0-9]+)?)', response)
    reason = re.search(r'"reason"\s*:\s*"([\s\S]*)\}\s*$', response)
    if not (match and confidence and reason):
        return response, parsed, None
    value = float(confidence.group(1))
    if not 0 <= value <= 1:
        return response, parsed, None
    text = reason.group(1).strip()
    if text.endswith('"'):
        text = text[:-1]
    normalized = json.dumps(
        {"match": match.group(1).lower() == "true", "confidence": value, "reason": text}
    )
    repaired = h["_parse_llm_track_verify_response"](normalized)
    return (
        normalized,
        repaired,
        {
            "kind": "repair_reason_string_delimiters_only",
            "decision_changed": False,
            "response_original": response,
        },
    )


def molmo_backend():
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    from spatialafford.models.molmo_hf_batch import MolmoHFBatch

    backend = MolmoHFBatch(MODELS / "molmo", max_tokens=512)

    def prepare(self, task):
        imgs = [Image.open(p).convert("RGB") for p in task["images"]]
        for crops in [12, 6, 4, 2, 1]:
            singles = [
                self.processor.process(
                    images=[im], text=task["prompt"], sequence_length=None, max_crops=crops
                )
                for im in imgs
            ]
            tokens = self.processor.get_tokens_input(task["prompt"], "role", True)
            text_ids = torch.tensor(tokens, dtype=singles[0]["input_ids"].dtype)
            blocks = []
            indexes = []
            offset = 0
            occupied = set()
            for single in singles:
                if not torch.equal(single["input_ids"][-len(tokens) :], text_ids):
                    raise RuntimeError("Molmo text suffix changed")
                block = single["input_ids"][1 : -len(tokens)]
                index = single["image_input_idx"]
                index = torch.where(index >= 0, index + offset, index)
                positions = (
                    set(index[index >= 0].tolist())
                    if index.ndim == 1
                    else set(index[index >= 0].reshape(-1).tolist())
                )
                if positions & occupied:
                    raise RuntimeError("Cross-image token mapping overlap")
                occupied.update(positions)
                blocks.append(block)
                indexes.append(index)
                offset += block.numel()
            batch = {
                "input_ids": torch.cat([singles[0]["input_ids"][:1], *blocks, text_ids]),
                "images": torch.cat([x["images"] for x in singles]),
                "image_masks": torch.cat([x["image_masks"] for x in singles]),
                "image_input_idx": torch.cat(indexes),
            }
            if any(i >= batch["input_ids"].numel() for i in occupied):
                raise RuntimeError("Molmo image mapping out of range")
            n = batch["input_ids"].numel()
            if n + 512 <= 4096:
                break
        else:
            raise RuntimeError("Cannot preserve all CVC views within Molmo context")
        task["processor"] = {
            "images": len(imgs),
            "max_crops_per_image": crops,
            "input_tokens": n,
            "complete_input_preserved": True,
            "mapping": "single_image_blocks_with_accumulated_offsets_v1",
            "cross_image_mapping_disjoint": True,
        }
        for single, index in zip(singles, indexes):
            valid = single["image_input_idx"] >= 0
            if not torch.equal(
                single["input_ids"][single["image_input_idx"][valid]],
                batch["input_ids"][index[valid]],
            ):
                raise RuntimeError("Molmo image patches bound to wrong token type")
        return batch

    backend.prepare = types.MethodType(prepare, backend)
    return backend.infer


def molmo2_backend():
    import gc, torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    processor = AutoProcessor.from_pretrained((MODELS / "molmo2").resolve(), trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model = (
        AutoModelForImageTextToText.from_pretrained(
            (MODELS / "molmo2").resolve(),
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    limit = [4]
    from spatialafford.models.molmo2_inputs import prepare_inputs

    def native(batch):
        inputs, width, tokens, counts = prepare_inputs(processor, batch, "cvc")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        responses = processor.tokenizer.batch_decode(ids[:, width:], skip_special_tokens=True)
        for task, count, n in zip(batch, counts, tokens):
            task["processor"] = {
                "images": count,
                "input_tokens": n,
                "complete_input_preserved": True,
                "native_batch_size": len(batch),
            }
        return responses

    def infer(batch):
        if len(batch) > limit[0]:
            result = []
            for i in range(0, len(batch), limit[0]):
                result.extend(infer(batch[i : i + limit[0]]))
            return result
        try:
            return native(batch)
        except torch.OutOfMemoryError:
            if len(batch) < 2:
                raise
            limit[0] = max(1, len(batch) // 2)
            print("CVC_RETRY_SMALLER_BATCH", limit[0], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(batch) // 2
        return infer(batch[:mid]) + infer(batch[mid:])

    return infer


def qwen_backend():
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODELS / "qwen", trust_remote_code=True)
    llm = LLM(
        model=str(MODELS / "qwen"),
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        max_model_len=16384,
        max_num_seqs=8,
        enforce_eager=True,
        seed=base_seed(),
        limit_mm_per_prompt={"image": 8},
        mm_processor_cache_gb=0,
    )
    sampling = SamplingParams(
        seed=base_seed(), temperature=0, top_p=0.8, top_k=20, presence_penalty=1.5, max_tokens=8000
    )

    def infer(batch):
        requests = []
        for task in batch:
            images = [Image.open(p).convert("RGB") for p in task["images"]]
            content = [{"type": "image"} for _ in images] + [
                {"type": "text", "text": task["prompt"]}
            ]
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            requests.append({"prompt": prompt, "multi_modal_data": {"image": images}})
            task["processor"] = {"images": len(images), "complete_input_preserved": True}
        results = [r.outputs[0].text for r in llm.generate(requests, sampling, use_tqdm=False)]
        for i, response in enumerate(results):
            if helpers()["_parse_llm_track_verify_response"](response) is None:
                request = dict(requests[i])
                prompt = request["prompt"]
                request["prompt"] = (
                    prompt + "</think>\n" if prompt.rstrip().endswith("<think>") else prompt
                )
                repaired = (
                    llm.generate(
                        [request],
                        SamplingParams(seed=base_seed(), temperature=0, max_tokens=512),
                        use_tqdm=False,
                    )[0]
                    .outputs[0]
                    .text
                )
                batch[i]["direct_json_repair_original"] = response
                results[i] = repaired
        return results

    return infer


def main():
    seed_everything(include_torch=True)
    parser = argparse.ArgumentParser(description="Visual verification of CVC entities")
    parser.add_argument("--model", required=True, choices=["qwen", "molmo", "molmo2"])
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    tuning = ROOT / "logs" / args.model / "cvc_concurrency.json"
    if tuning.is_file():
        override = json.loads(tuning.read_text())
        if "batch" in override:
            args.batch = max(1, int(override["batch"]))
    initialize()
    h = helpers()
    folder = runtime(args.model) / "cvc_generated"
    owned = []
    for task in tasks()[args.shard :: NUM_SHARDS]:
        path = folder / (task["key"] + ".json")
        cached = json.loads(path.read_text()) if path.exists() else {}
        hashes = [rgb_sha256(p) for p in task["images"]]
        if (
            cached.get("model") == args.model
            and cached.get("prompt") == task["prompt"]
            and cached.get("input_rgb_sha256") == hashes
            and isinstance((cached.get("parsed") or {}).get("match"), bool)
        ):
            continue
        owned.append(task)
    if not owned:
        return
    backend = {"molmo": molmo_backend, "molmo2": molmo2_backend, "qwen": qwen_backend}
    infer = backend[args.model]()
    start = time.time()
    bad = []
    for off in range(0, len(owned), args.batch):
        batch = owned[off : off + args.batch]
        responses = infer(batch)
        if len(responses) != len(batch):
            raise RuntimeError("CVC response count mismatch")
        for task, response in zip(batch, responses):
            response, parsed, repair = parse_response(response, h)
            atomic(
                folder / (task["key"] + ".json"),
                {
                    "model": args.model,
                    **task,
                    "input_rgb_sha256": [rgb_sha256(p) for p in task["images"]],
                    "response": response,
                    "parsed": parsed,
                    "format_repair": repair,
                },
            )
            if parsed is None or not isinstance(parsed.get("match"), bool):
                bad.append(task["key"])
        print(
            "CVC", args.model, args.shard, min(off + args.batch, len(owned)), len(owned), flush=True
        )
    atomic(
        ROOT / "logs" / args.model / f"cvc_shard{args.shard}.json",
        {"requested": len(owned), "invalid": bad, "seconds": time.time() - start},
    )
    if bad:
        raise RuntimeError(f"CVC JSON failures: {len(bad)}; see shard log")


if __name__ == "__main__":
    main()
