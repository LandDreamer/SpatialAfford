"""Compatibility names for source algorithms; inference is provided by workers."""


class LegacyVLM:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Use the configured SpatialAfford model worker for inference.")


class QwenVLM(LegacyVLM):
    pass
