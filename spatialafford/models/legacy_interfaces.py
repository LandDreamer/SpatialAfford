"""Compatibility names for source algorithms; inference is provided by workers."""
class Doubao1_5ThinkingVisionPro_2:
    def __init__(self,*args,**kwargs):
        raise RuntimeError("Use the configured SpatialAfford model worker for inference.")
class QwenVLM(Doubao1_5ThinkingVisionPro_2):
    pass
