"""Batch the historical Molmo forward/cache protocol without vLLM conversion."""


import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor
from spatialafford.randomness import seed_everything


class MolmoHFBatch:
    def __init__(self, path, max_tokens=200):
        seed_everything(include_torch=True)
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path, trust_remote_code=True, torch_dtype=torch.bfloat16
            )
            .to("cuda")
            .eval()
        )
        self.max_tokens = max_tokens

    def prepare(self, task):
        return self.processor.process(
            images=[Image.open(task["saved_image"]).convert("RGB")],
            text="Points to all the interactable part in order to " + task["text"],
        )

    @torch.inference_mode()
    def infer(self, tasks):
        inputs = [self.prepare(task) for task in tasks]
        b = len(inputs)
        length = max(x["input_ids"].shape[0] for x in inputs)
        crops = max(x["images"].shape[0] for x in inputs)
        ids = torch.full((b, length), -1, dtype=torch.long, device="cuda")
        first = inputs[0]
        images = torch.full(
            (b, crops, *first["images"].shape[1:]), -1, dtype=torch.bfloat16, device="cuda"
        )
        masks = torch.zeros(
            (b, crops, *first["image_masks"].shape[1:]),
            dtype=first["image_masks"].dtype,
            device="cuda",
        )
        image_idx = torch.full(
            (b, crops, *first["image_input_idx"].shape[1:]),
            -1,
            dtype=first["image_input_idx"].dtype,
            device="cuda",
        )
        for i, item in enumerate(inputs):
            n = item["input_ids"].shape[0]
            c = item["images"].shape[0]
            ids[i, :n] = item["input_ids"].to("cuda")
            images[i, :c] = item["images"].to(device="cuda", dtype=torch.bfloat16)
            masks[i, :c] = item["image_masks"].to("cuda")
            image_idx[i, :c] = item["image_input_idx"].to("cuda")
        attention = ids != -1
        positions = torch.clamp(torch.cumsum(attention.to(torch.int32), dim=-1) - 1, min=0)
        last = attention.long().sum(-1) - 1
        attention = torch.cat(
            [attention, torch.ones((b, self.max_tokens), dtype=torch.bool, device="cuda")], dim=1
        )
        out = self.model(
            input_ids=ids,
            attention_mask=attention,
            position_ids=positions,
            images=images,
            image_masks=masks,
            image_input_idx=image_idx,
            use_cache=True,
            last_logits_only=True,
            append_last_valid_logits=last,
            return_dict=True,
        )
        past = out.past_key_values
        generated = [[] for _ in inputs]
        finished = [False] * b
        eos = self.processor.tokenizer.eos_token_id
        for _ in range(self.max_tokens):
            logits = out.logits[:, -1, :] if out.logits.ndim == 3 else out.logits
            next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            for i, token in enumerate(next_ids[:, 0].tolist()):
                if not finished[i]:
                    generated[i].append(token)
                    finished[i] = eos is not None and token == eos
            if all(finished):
                break
            if eos is not None:
                for i, done in enumerate(finished):
                    if done:
                        next_ids[i, 0] = eos
            positions = positions[:, -1:] + 1
            out = self.model(
                input_ids=next_ids,
                attention_mask=attention,
                position_ids=positions,
                past_key_values=past,
                use_cache=True,
                last_logits_only=True,
                return_dict=True,
            )
            past = out.past_key_values
        return [
            self.processor.tokenizer.decode(x, skip_special_tokens=True).split("<|endoftext|>")[0]
            for x in generated
        ]
