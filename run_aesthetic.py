# run_aesthetic.py
import os, math
import numpy as np
from PIL import Image
import qrcode
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDIMScheduler

import srpg as srpg_mod
from vis_attn import ensure_dir, set_decoder_self_attn_processors

def qr_core_bbox(qr_img: Image.Image, thr: int = 250):
    arr = np.array(qr_img.convert("RGB"))
    mask = np.any(arr < thr, axis=2)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return 0, 0, qr_img.size[0]-1, qr_img.size[1]-1
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

def make_qr_from_cfg(qr_cfg) -> Image.Image:
    qr = qrcode.QRCode(
        version=None,
        error_correction=_qr_ec_level(qr_cfg.error_correction),
        box_size=qr_cfg.module_size,
        border=qr_cfg.border,
    )
    qr.add_data(qr_cfg.payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    out_size = img.size[0]

    # -----------------------------
    # QR structural information
    # -----------------------------
    version = qr.version
    modules = qr.modules_count            # border 제외 순수 grid
    border = qr.border
    box = qr.box_size

    total_modules = modules + 2 * border  # 실제 전체 grid
    expected_pixels = total_modules * box

    print("========== QR INFO ==========")
    print(f"Version            : {version}")
    print(f"Payload length     : {len(qr_cfg.payload)}")
    print(f"Error correction   : {qr_cfg.error_correction}")
    print(f"Modules (no border): {modules}")
    print(f"Border             : {border}")
    print(f"Total modules      : {total_modules}")
    print(f"Module size(px)    : {box}")
    print(f"Expected size(px)  : {expected_pixels}")
    print(f"Actual image size  : {out_size}")
    print(f"Divisible by 8     : {out_size % 8 == 0}")
    print("=============================")


    return img, out_size # img.resize((qr_cfg.out_size, qr_cfg.out_size), resample=Image.NEAREST)

def make_border_exclusion_latent_mask(
    qr_img: Image.Image,
    out_size: int,
    device: str,
    dtype: torch.dtype,
    pad_px: int = 0,
    thr: int = 250,
):
    x0, y0, x1, y1 = qr_core_bbox(qr_img, thr=thr)
    x0 = max(0, x0 - pad_px); y0 = max(0, y0 - pad_px)
    x1 = min(out_size - 1, x1 + pad_px); y1 = min(out_size - 1, y1 + pad_px)

    m_img = torch.zeros((1, 1, out_size, out_size), device=device, dtype=dtype)
    m_img[:, :, y0:y1+1, x0:x1+1] = 1.0

    # 512 -> 64 (stable diffusion latent)
    m_lat = F.interpolate(m_img, scale_factor=1/8, mode="nearest")
    return m_lat  # (1,1,64,64)

@torch.no_grad()
def vae_decode_01(pipe, x0_latent):
    img = pipe.vae.decode(x0_latent / pipe.vae.config.scaling_factor).sample
    return (img / 2 + 0.5).clamp(0, 1)

@torch.no_grad()
def vae_encode_latent(pipe, img_01, device, dtype):
    x = (img_01 * 2 - 1).to(device=device, dtype=dtype)
    lat = pipe.vae.encode(x).latent_dist.sample()
    return lat * pipe.vae.config.scaling_factor

def _qr_ec_level(s: str):
    s = s.upper()
    m = {
        "L": qrcode.constants.ERROR_CORRECT_L,
        "M": qrcode.constants.ERROR_CORRECT_M,
        "Q": qrcode.constants.ERROR_CORRECT_Q,
        "H": qrcode.constants.ERROR_CORRECT_H,
    }
    return m.get(s, qrcode.constants.ERROR_CORRECT_H)

@torch.no_grad()
def pil_to_latent(pipe, image, device, dtype):
    x = pipe.image_processor.preprocess(image.convert("RGB")).to(device=device, dtype=dtype)
    lat = pipe.vae.encode(x).latent_dist.sample()
    return lat * pipe.vae.config.scaling_factor

@torch.no_grad()
def latent_to_pil(pipe, latents):
    lat = latents / pipe.vae.config.scaling_factor
    x = pipe.vae.decode(lat).sample
    x = (x / 2 + 0.5).clamp(0, 1)
    x = x.detach().cpu().permute(0, 2, 3, 1).float().numpy()[0]
    return Image.fromarray((x * 255).astype(np.uint8))

@torch.no_grad()
def get_prompt_embeds(pipe, text: str, device, dtype):
    inputs = pipe.tokenizer(text, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                            truncation=True, return_tensors="pt")
    ids = inputs.input_ids.to(device)
    emb = pipe.text_encoder(ids)[0]
    return emb.to(device=device, dtype=dtype)

def cfg_eps(eps_c, eps_u, s):
    return eps_u + s * (eps_c - eps_u)

@torch.no_grad()
def ddim_inversion_eps_with_attn_cache(pipe, z0, timesteps, device, dtype, attn_state, inv_prompt="", inv_negative=""):
    pe = get_prompt_embeds(pipe, inv_prompt, device, dtype)
    latents = z0.clone()
    eps_fwd = []

    sched = pipe.scheduler
    alphas = sched.alphas_cumprod.to(device=device)
    t_rev = timesteps.flip(0)

    attn_state["mode"] = "cache"
    attn_state["enabled"] = True

    for i in range(len(t_rev) - 1):
        t = t_rev[i]; t_next = t_rev[i+1]
        t_int = int(t.item())
        attn_state["t"] = t_int
        attn_state["i"] = i

        latent_in = sched.scale_model_input(latents, t)
        eps = pipe.unet(latent_in, t, encoder_hidden_states=pe).sample

        a_t = alphas[t]; a_next = alphas[t_next]
        x0 = (latents - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
        latents = torch.sqrt(a_next) * x0 + torch.sqrt(1 - a_next) * eps

        eps_fwd.append(eps.clone())

    return eps_fwd, latents

@torch.no_grad()
def run(cfg):
    device = cfg.device
    dtype = torch.float16 if (device.startswith("cuda") and cfg.use_fp16_if_cuda) else torch.float32

    pipe = None
    try:
        pipe = StableDiffusionPipeline.from_pretrained(cfg.diff.model_id, torch_dtype=dtype,
                                                       safety_checker=None, requires_safety_checker=False).to(device)
    except:
        pipe = StableDiffusionPipeline.from_single_file(cfg.diff.model_id, torch_dtype=dtype,
                                                        safety_checker=None, requires_safety_checker=False).to(device)
    pipe.enable_attention_slicing() # vram 부담은 덜하지만, 속도는 느려진다.
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler.set_timesteps(cfg.diff.steps, device=device)
    timesteps = pipe.scheduler.timesteps

    # SRPG
    sr = srpg_mod.ScanningRobustPerceptualGuidance(
        module_size=cfg.qr.module_size,
        scanning_robust_guidance_scale=cfg.srpg.scale,
    ).to(device)
    sr.num_updates = cfg.srpg.num_updates
    sr.lr = cfg.srpg.lr

    # Attn state
    attn_state = dict(
        mode="cache", t=-1, i=-1, lam=0.0,
        enabled=True,

        pool=cfg.ctrl.attn_pool,
        cache_every=cfg.ctrl.cache_every,
        cache={},

        # vis (AM/epsmix와 분리)
        vis_enabled=cfg.ctrl.vis_enabled,
        vis_every=cfg.ctrl.vis_every,
        dir_qr=cfg.paths.attn_qr_dir,
        dir_gen=cfg.paths.attn_gen_dir,
        out_size=cfg.qr.out_size,
        target_blocks=cfg.ctrl.target_blocks,
    )
    ensure_dir(cfg.paths.attn_qr_dir)
    ensure_dir(cfg.paths.attn_gen_dir)
    set_decoder_self_attn_processors(pipe.unet, attn_state, only_decoder=True)

    # QR
    qr_img, out_size = make_qr_from_cfg(cfg.qr)
    cfg.qr.out_size = out_size
    z0_qr = pil_to_latent(pipe, qr_img, device, dtype)

    qrcode_np = np.array(qr_img.convert("L"), dtype=np.float32) / 255.0
    qrcode_t = torch.from_numpy(qrcode_np)[None, None].to(device=device, dtype=dtype)
    qrcode_bin = (qrcode_t > 0.5).float()
    pad = cfg.qr.padding

    eps_qr_by_t = {}
    zT_inv = None

    if cfg.ctrl.do_inversion:
        eps_fwd, zT_inv = ddim_inversion_eps_with_attn_cache(
            pipe, z0_qr, timesteps, device, dtype, attn_state
        )
        t_rev = timesteps.flip(0)
        eps_qr_by_t = {int(t_rev[i].item()): eps_fwd[i] for i in range(len(eps_fwd))}

    # text embeds
    pe = get_prompt_embeds(pipe, cfg.diff.prompt, device, dtype)
    ne = get_prompt_embeds(pipe, cfg.diff.negative_prompt, device, dtype)

    # init latents (mix core only 로직은 네 코드 그대로 붙이면 됨)
    g = torch.Generator(device=device).manual_seed(cfg.diff.seed)
    # base noise always available
    zT_noise = torch.randn(z0_qr.shape, generator=g, device=z0_qr.device, dtype=z0_qr.dtype)

    # mask (core=1)
    m_lat = make_border_exclusion_latent_mask(
        qr_img, cfg.qr.out_size, device, dtype,
        pad_px=cfg.qr.core_pad_px,
        thr=cfg.qr.bbox_thr,
    )
    m_lat = F.interpolate(m_lat, size=(z0_qr.shape[-2], z0_qr.shape[-1]), mode="nearest").to(device=z0_qr.device, dtype=z0_qr.dtype)

    # choose zT_start
    if cfg.ctrl.zt_source == "noise":
        latents = zT_noise
    elif cfg.ctrl.zt_source == "inversion":
        if zT_inv is None:
            raise ValueError("zt_source='inversion' requires ctrl.do_inversion=True")
        latents = zT_inv
    else:  # "blend"
        if zT_inv is None:
            raise ValueError("zt_source='blend' requires ctrl.do_inversion=True")
        latents = zT_noise * (1.0 - m_lat) + zT_inv * m_lat

    attn_state["mode"] = "blend"

    n = len(timesteps)
    for i, t in enumerate(timesteps):
        t_int = int(t.item())
        attn_state["t"] = t_int
        attn_state["i"] = i
        sfrac = i / max(len(timesteps) - 1, 1)

        if cfg.ctrl.am_enabled and (cfg.ctrl.start_frac <= sfrac <= cfg.ctrl.end_frac):
            attn_state["lam"] = cfg.ctrl.lambda_
        else:
            attn_state["lam"] = 0.0

        latent_in = pipe.scheduler.scale_model_input(latents, t)

        eps_u = pipe.unet(latent_in, t, encoder_hidden_states=ne).sample
        eps_c = pipe.unet(latent_in, t, encoder_hidden_states=pe).sample
        eps_text = cfg_eps(eps_c, eps_u, cfg.diff.guidance_scale)

        if cfg.ctrl.epsmix_enabled and cfg.ctrl.do_inversion:
            eps_qr = eps_qr_by_t.get(int(t.item()), torch.zeros_like(eps_text))
            eps_mix = eps_text + cfg.ctrl.mix_w * m_lat * (eps_qr - eps_text)
        else:
            eps_mix = eps_text

        x_t = latents
        step_out = pipe.scheduler.step(
            eps_mix, t, latents,
            eta=0.0,
            generator=g,
            return_dict=True
        )
        x0_pred = step_out.pred_original_sample

        if cfg.srpg.enabled:
            img_pred_01 = vae_decode_01(pipe, x0_pred)

            with torch.enable_grad():
                img_proj_01 = sr.optimize_image(
                    image_01=srpg_mod.crop_padding(img_pred_01, pad),
                    qrcode_bin=srpg_mod.crop_padding(qrcode_bin, pad),
                )

            x0_proj = vae_encode_latent(pipe, img_proj_01, device=device, dtype=dtype)

            alpha_t = pipe.scheduler.alphas_cumprod[t]
            beta_t = 1 - alpha_t
            eps_proj = (x_t - torch.sqrt(alpha_t) * x0_proj) / torch.sqrt(beta_t)

            t_prev = timesteps[i+1] if i < n-1 else None
            if t_prev is not None:
                alpha_prev = pipe.scheduler.alphas_cumprod[t_prev]
            else:
                alpha_prev = pipe.scheduler.final_alpha_cumprod
            beta_prev = 1 - alpha_prev

            latents = (torch.sqrt(alpha_prev) * x0_proj + torch.sqrt(beta_prev) * eps_proj).detach()
        else:
            latents = step_out.prev_sample

        if cfg.save_intermediate and (i % cfg.save_every == 0 or i == n-1):
            ensure_dir(cfg.paths.steps_dir)
            latent_to_pil(pipe, latents).save(os.path.join(cfg.paths.steps_dir, f"step_{i:03d}_t{t_int}.png"))

    out = latent_to_pil(pipe, latents)
    return out, qr_img