from __future__ import annotations

import base64
import io

import httpx
import numpy as np
import openai
from PIL import Image
from spatialafford.randomness import base_seed


def _encode_png(image) -> str:
    if isinstance(image, (str, bytes)):
        with open(image, "rb") as stream:
            payload = stream.read()
    else:
        array = np.asarray(image, dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(array, mode="RGB").save(buffer, format="PNG")
        payload = buffer.getvalue()
    return base64.b64encode(payload).decode("ascii")


class LocalQwenVLM:
    MODEL_ALIASES = {
        "qwen3-vl-4b-instruct": "Qwen/Qwen3-VL-4B-Instruct",
        "qwen3-vl-8b-instruct": "Qwen/Qwen3-VL-8B-Instruct",
        "qwen3-vl-4b-thinking": "Qwen/Qwen3-VL-4B-Thinking",
        "qwen3-vl-8b-thinking": "Qwen/Qwen3-VL-8B-Thinking",
        "qwen3-vl-32b-thinking": "Qwen/Qwen3-VL-32B-Thinking",
    }

    def __init__(
        self,
        model: str = "qwen3-vl-8b-thinking",
        port: int = 8000,
        max_tokens: int = 2000,
        thinking_type: str = "enabled",
        timeout: int = 3600,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        presence_penalty: float = 1.5,
    ):
        self.model = self.MODEL_ALIASES.get(str(model), str(model))
        self.max_tokens = int(max_tokens)
        self.thinking_type = str(thinking_type)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.presence_penalty = float(presence_penalty)
        self.client = openai.OpenAI(
            api_key="EMPTY",
            base_url=f"http://127.0.0.1:{int(port)}/v1",
            timeout=int(timeout),
            http_client=httpx.Client(trust_env=False),
        )

    def get_result(self, text: str = "", images=None, disable_thinking: bool = False):
        content = []
        if images is not None:
            if not isinstance(images, (tuple, list, set)):
                images = [images]
            for image in images:
                encoded = _encode_png(image)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}", "detail": "high"},
                    }
                )
        content.append({"type": "text", "text": str(text)})
        thinking_type = "disabled" if disable_thinking else self.thinking_type
        result = self.client.chat.completions.create(
            model=self.model,
            seed=base_seed(),
            messages=[{"role": "user", "content": content}],
            extra_body={
                "top_k": self.top_k,
                "chat_template_kwargs": {
                    "enable_thinking": thinking_type != "disabled",
                    "preserve_thinking": False,
                },
            },
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            presence_penalty=self.presence_penalty,
        )
        return result.choices[0].message.content or ""

