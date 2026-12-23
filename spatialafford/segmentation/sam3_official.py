"""Official SAM3 image/text interface, matching the supplied SAM3 reference code."""

from pathlib import Path
import sys
from types import SimpleNamespace
from spatialafford.randomness import DEFAULT_SEED, seed_everything


class Sam3ImageAdapter:
    def __init__(self, cfg):
        seed_everything(cfg.get("seed", DEFAULT_SEED), include_torch=True)
        import torch

        if cfg.get("sam3_code"):
            sys.path.insert(0, str(Path(cfg["sam3_code"]).resolve()))
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        kwargs = {"checkpoint_path": cfg["checkpoints"]["sam3"], "device": "cuda"}
        if cfg.get("sam3_bpe_path"):
            vocabulary = Path(cfg["sam3_bpe_path"])
            if not vocabulary.is_file():
                raise FileNotFoundError(f"SAM3 tokenizer vocabulary missing: {vocabulary}")
            kwargs["bpe_path"] = str(vocabulary)
        model = build_sam3_image_model(**kwargs)
        self.processor = Sam3Processor(model, confidence_threshold=cfg["presegment"]["confidence"])
        self.state = None

    def set_image(self, image):
        import torch
        from PIL import Image

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.state = self.processor.set_image(Image.fromarray(image))

    def __call__(self, text):
        import torch

        outputs = []
        for prompt in text:
            self.processor.reset_all_prompts(self.state)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                self.state = self.processor.set_text_prompt(state=self.state, prompt=prompt)
            masks = self.state.get("masks")
            scores = self.state.get("scores")
            if masks is None or scores is None:
                continue
            if masks.ndim == 4:
                masks = masks[:, 0]
            outputs.append(
                SimpleNamespace(
                    masks=SimpleNamespace(data=masks), boxes=SimpleNamespace(conf=scores)
                )
            )
        return outputs
