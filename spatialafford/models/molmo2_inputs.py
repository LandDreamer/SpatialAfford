"""Native Molmo2 image/chat preparation for CVC and grounding."""

from PIL import Image


def prepare_inputs(processor, batch, stage):
    images = []
    texts = []
    counts = []
    for task in batch:
        paths = task["images"] if stage == "cvc" else [task["saved_image"]]
        pictures = [Image.open(p).convert("RGB") for p in paths]
        text = (
            task["prompt"]
            if stage == "cvc"
            else "Points to all the interactable part in order to " + task["text"]
        )
        message = [
            {
                "role": "user",
                "content": [{"type": "image", "image": im} for im in pictures]
                + [{"type": "text", "text": text}],
            }
        ]
        texts.append(
            processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        )
        images.extend(pictures)
        counts.append(len(pictures))
    if stage == "cvc" and len(batch) == 1:
        inputs = processor(text=texts[0], images=images, return_tensors="pt")
    else:
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
    return inputs, inputs["input_ids"].shape[1], inputs["attention_mask"].sum(-1).tolist(), counts
