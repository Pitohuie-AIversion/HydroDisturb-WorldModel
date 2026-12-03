"""Frozen OpenAI CLIP ViT-B/32 text features for the candidate condition path."""

from functools import lru_cache
import os
from pathlib import Path

import torch
from torch import nn

from stage1.io.manifest import sha256_file


CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


@lru_cache(maxsize=1)
def _load_clip(path: Path):
    if not path.is_file() or sha256_file(path) != CLIP_SHA256:
        raise ValueError("FLOW3D_CLIP_WEIGHTS must point to the official OpenAI CLIP ViT-B/32 checkpoint")
    try:
        import clip
    except ImportError as exc:
        raise ImportError("Install the openai/CLIP package to encode a new forecast prompt") from exc
    net, _ = clip.load(str(path), device="cpu", jit=False)
    return clip.tokenize, net.eval().requires_grad_(False)


class FrozenCLIPPrompts(nn.Module):
    """Store exact prompt features with the forecaster; encode new prompts from authenticated local weights."""

    def __init__(self):
        super().__init__()
        self.features = {}

    def get_extra_state(self):
        return {"model_sha256": CLIP_SHA256, "features": self.features}

    def set_extra_state(self, state):
        if state["model_sha256"] != CLIP_SHA256:
            raise ValueError("unexpected CLIP text encoder identity")
        self.features = {}
        for prompt, vector in state["features"].items():
            if (not isinstance(prompt, str) or not prompt.strip() or vector.shape != (512,)
                    or not torch.isfinite(vector).all() or not torch.isclose(vector.norm(), vector.new_tensor(1.), atol=1e-5)):
                raise ValueError("invalid stored CLIP prompt feature")
            self.features[prompt] = vector.detach().cpu().float()

    @torch.no_grad()
    def forward(self, prompts, device, dtype):
        missing = list(dict.fromkeys(p for p in prompts if p and p not in self.features))
        if missing:
            path = Path(os.environ.get("FLOW3D_CLIP_WEIGHTS", "~/.cache/clip/ViT-B-32.pt")).expanduser()
            tokenize, net = _load_clip(path.resolve())
            encoded = net.encode_text(tokenize(missing, truncate=False)).float()
            if not torch.isfinite(encoded).all() or (encoded.norm(dim=-1) == 0).any():
                raise ValueError("CLIP produced an invalid text embedding")
            vectors = torch.nn.functional.normalize(encoded, dim=-1)
            self.features.update((p, vec.clone()) for p, vec in zip(missing, vectors, strict=True))
        result = torch.zeros(len(prompts), 513)
        for i, prompt in enumerate(prompts):
            if prompt:
                result[i, 0] = 1.
                result[i, 1:] = self.features[prompt]
        return result.to(device=device, dtype=dtype)
