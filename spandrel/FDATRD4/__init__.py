from spandrel.util import KeyCondition

from ...__helpers.model_descriptor import Architecture, ImageModelDescriptor, StateDict
from .__arch.fdat_rd4 import FDATRD4, RD4_META_KEY, describe_resize, fdat_rd4_config_from_state_dict


class FDATRD4Arch(Architecture[FDATRD4]):
    """FDAT-RD4: 2x SR architecture with (10,30) 2D RoPE shifted windows, 5x5 pooled dictionary,
    SwiGLU GatedConvFFN, RMSNorm + LayerScale, and progressive PixelShuffle4x tail.
    Detected unambiguously by the 'MetaFDATRD4' marker."""

    def __init__(self):
        super().__init__(
            id="FDAT-RD4",
            detect=KeyCondition.has_all(
                RD4_META_KEY,
                "conv_first.1.weight",
                "groups.0.blocks.0.n1.weight",
                "groups.0.blocks.0.ffn.fc1.weight",
                "upsampler.conv1.weight",
                "upsampler.conv2.weight",
            ),
        )

    def load(self, state_dict: StateDict) -> ImageModelDescriptor[FDATRD4]:
        cfg = fdat_rd4_config_from_state_dict(state_dict)
        model = FDATRD4(**cfg)
        tags = [f"{cfg['embed_dim']}dim", f"stem-{cfg['stem']}"]
        if cfg["stem"] == "resize":
            tags.append(f"pre-{describe_resize(model.pre.MetaResize)}")
        if cfg["embed_dim"] == 128:
            tags.append("medium")
        desc = ImageModelDescriptor(
            model,
            state_dict,
            architecture=self,
            purpose="SR",
            tags=tags,
            supports_half=True,
            supports_bfloat16=True,
            scale=2,
            input_channels=cfg["num_in_ch"],
            output_channels=cfg["num_out_ch"],
        )
        desc.model.prepare_for_export()
        return desc


__all__ = ["FDATRD4Arch", "FDATRD4"]
