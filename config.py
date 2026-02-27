from dataclasses import dataclass, field
from typing import Tuple, Literal, Optional

@dataclass
class QRConfig:
    payload: str = "https://example.com/your-link-or-text"
    out_size: Optional[int] = None

    # qrcode lib params
    border: int = 2
    error_correction: str = "M"  # "L","M","Q","H"

    padding: int = 0

    # core bbox mask 확장/축소 (latent mixing / eps mixing에서 core 영역 정의)
    core_pad_px: int = 0
    # qr_core_bbox() threshold (RGB에서 thr 미만이면 "검은 영역"으로 간주)
    bbox_thr: int = 250
    module_size: int = 16

@dataclass
class ControlConfig:
    # --- Inversion / zT control ---
    do_inversion: bool = True              # eps_qr_by_t + attn cache 생성 여부
    zt_source: Literal["noise","inversion","blend"] = "blend"

    # --- Attention Map (AM) control ---
    am_enabled: bool = True                # lam schedule이 0이어도, on/off를 명시적으로 분리
    lambda_: float = 1.0
    start_frac: float = 0.0
    end_frac: float = 1.0
    attn_pool: int = 1
    cache_every: int = 1

    # --- eps mixing control ---
    epsmix_enabled: bool = True            # mix_w=0이어도 “epsmix 자체”를 분리 제어
    mix_w: float = 0.5

    # --- Visualization control ---
    vis_enabled: bool = False               # AM/epsmix와 무관하게 시각화 on/off
    vis_every: int = 10
    target_blocks: Tuple[str, ...] = (
        "up_blocks.1.attentions.2",
        "up_blocks.2.attentions.2",
    )

@dataclass
class DiffusionConfig:
    model_id: str = "https://huggingface.co/XpucT/Deliberate/blob/main/Deliberate_v6.safetensors"
    prompt: str = "raining night ,village road,"
    negative_prompt: str = "blush,extra fingers,fewer fingers,(low quality, worst quality:1.4), (bad anatomy), (inaccurate limb:1.2),bad composition, inaccurate eyes, extra digit,fewer digits,(extra arms:1.2),umbrella,",
    steps: int = 50
    guidance_scale: float = 7.0
    seed: int = 1004

@dataclass
class SRPGConfig:
    enabled: bool = True
    scale: float = 1.0
    num_updates: int = 100
    lr: float = 1e-5

@dataclass
class Paths:
    outputs_dir: str = "outputs"
    steps_dir: str = "outputs/steps_am_cache"
    attn_qr_dir: str = "outputs/attn_qr"
    attn_gen_dir: str = "outputs/attn_gen"

@dataclass
class RunConfig:
    device: str = "cuda"
    use_fp16_if_cuda: bool = True
    save_intermediate: bool = True
    save_every: int = 5

    paths: Paths = field(default_factory=Paths)
    diff: DiffusionConfig = field(default_factory=DiffusionConfig)
    qr: QRConfig = field(default_factory=QRConfig)
    ctrl: ControlConfig = field(default_factory=ControlConfig)
    srpg: SRPGConfig = field(default_factory=SRPGConfig)