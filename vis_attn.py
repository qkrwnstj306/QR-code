# vis_attn.py
import os, math
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def _infer_hw(seq_len: int):
    h = int(math.isqrt(seq_len))
    if h * h == seq_len:
        return h, h
    for hh in range(h, 0, -1):
        if seq_len % hh == 0:
            return hh, seq_len // hh
    return None, None

def _tokens_to_image(x, h, w):
    b, hw, c = x.shape
    return x.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()

def _image_to_tokens(x):
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)

def save_key_attention_map(attn_probs, layer_name, t_int, mode, out_dir, out_size):
    ensure_dir(out_dir)
    A = attn_probs.detach().float().mean(dim=0)  # (N,N) head+batch 평균

    # ✅ column-wise sum = dim=0 (rows over queries, columns are keys)
    key_map = A.sum(dim=0)  # (N,)

    N = key_map.shape[0]
    H = int(math.isqrt(N))
    if H * H == N:
        m2d = key_map.view(H, H)
    else:
        m2d = key_map.unsqueeze(0)

    m = m2d.cpu().numpy()
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    m -= m.min()
    if m.max() > 1e-8:
        m /= m.max()

    img = Image.fromarray((m * 255).astype(np.uint8), mode="L")
    img = img.resize((out_size, out_size), resample=Image.NEAREST)

    fname = f"{mode}_t{t_int}_{layer_name.replace('.', '_')}_key.png"
    img.save(os.path.join(out_dir, fname))

def save_attention_pca_map(attn_probs, layer_name, t_int, mode, out_dir, out_size):
    ensure_dir(out_dir)
    A = attn_probs.detach().float().mean(dim=0)  # (N,N)
    # SVD
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    pc1 = Vh[0]  # key-space PC1 (N,)

    N = pc1.shape[0]
    H = int(math.isqrt(N))
    if H * H == N:
        m2d = pc1.view(H, H)
    else:
        m2d = pc1.unsqueeze(0)

    m = m2d.cpu().numpy()
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    m -= m.min()
    if m.max() > 1e-8:
        m /= m.max()

    img = Image.fromarray((m * 255).astype(np.uint8), mode="L")
    img = img.resize((out_size, out_size), resample=Image.BILINEAR)

    fname = f"{mode}_t{t_int}_{layer_name.replace('.', '_')}_pca1.png"
    img.save(os.path.join(out_dir, fname))

class DecoderSelfAttnCacheBlend(AttnProcessor):
    def __init__(self, state: dict, layer_name: str):
        super().__init__()
        self.state = state
        self.layer_name = layer_name

    def _pool_tokens(self, tokens, pool: int):
        if pool == 1:
            return tokens, None, None, None

        B, N, C = tokens.shape
        H, W = _infer_hw(N)
        if H is None or (H % pool != 0) or (W % pool != 0):
            return tokens, None, None, None

        img = _tokens_to_image(tokens, H, W)
        img_p = F.avg_pool2d(img, kernel_size=pool, stride=pool)
        Hp, Wp = img_p.shape[-2:]
        tok_p = _image_to_tokens(img_p)
        return tok_p, H, W, (Hp, Wp)

    def _nearest_cached_t(self, t_int: int):
        cache = self.state["cache"].get(self.layer_name, {})
        if t_int in cache:
            return t_int
        if len(cache) == 0:
            return None
        keys = sorted(cache.keys())
        return min(keys, key=lambda k: abs(k - t_int))

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None):
        # cross-attn passthrough
        if encoder_hidden_states is not None:
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, temb)

        mode = self.state.get("mode", "cache")
        t_int = int(self.state.get("t", -1))
        i_step = int(self.state.get("i", -1))
        lam = float(self.state.get("lam", 0.0))
        pool = int(self.state.get("pool", 4))
        cache_every = int(self.state.get("cache_every", 1))

        if not self.state.get("enabled", True):
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, temb)
        if mode == "blend" and lam <= 0.0:
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, temb)

        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            tokens = hidden_states.view(b, c, h*w).transpose(1, 2)
        else:
            tokens = hidden_states

        tokens_p, H, W, HWp = self._pool_tokens(tokens, pool)
        if H is None and pool != 1:
            tokens_p, H, W, HWp = tokens, None, None, None
            pool = 1

        query = attn.head_to_batch_dim(attn.to_q(tokens_p))
        key   = attn.head_to_batch_dim(attn.to_k(tokens_p))
        value = attn.head_to_batch_dim(attn.to_v(tokens_p))

        attn_probs = attn.get_attention_scores(query, key, attention_mask)  # (B*heads,N,N)

        # ---- VIS ----
        if self.state.get("vis_enabled", False) and t_int >= 0:
            targets = self.state.get("target_blocks", ())
            if any(tb in self.layer_name for tb in targets):
                vis_every = int(self.state.get("vis_every", 1))
                if vis_every <= 1 or (i_step >= 0 and i_step % vis_every == 0):
                    out_size = int(self.state.get("out_size", 512))
                    out_dir = self.state["dir_qr"] if mode == "cache" else self.state["dir_gen"]
                    save_key_attention_map(attn_probs, self.layer_name, t_int, mode, out_dir, out_size)
                    save_attention_pca_map(attn_probs, self.layer_name, t_int, mode, out_dir, out_size)

        # ---- CACHE/BLEND ----
        if mode == "cache":
            if t_int >= 0 and (cache_every == 1 or t_int % cache_every == 0):
                self.state["cache"].setdefault(self.layer_name, {})
                self.state["cache"][self.layer_name][t_int] = attn_probs.detach().to(torch.float16).cpu()
            hs = torch.bmm(attn_probs, value)
        else:
            if lam > 0.0 and t_int >= 0:
                t_key = self._nearest_cached_t(t_int)
                if t_key is not None:
                    M_qr = self.state["cache"][self.layer_name][t_key].to(attn_probs.device, dtype=attn_probs.dtype)
                    attn_probs = (1.0 - lam) * attn_probs + lam * M_qr
            hs = torch.bmm(attn_probs, value)

        hs = attn.batch_to_head_dim(hs)
        hs = attn.to_out[0](hs)
        hs = attn.to_out[1](hs)

        if pool != 1:
            Hp, Wp = HWp
            hs_img = _tokens_to_image(hs, Hp, Wp)
            hs_up = F.interpolate(hs_img, size=(H, W), mode="bilinear", align_corners=False)
            hs = _image_to_tokens(hs_up)

        if input_ndim == 4:
            hs = hs.transpose(1, 2).view(b, c, h, w)

        return hs + residual

def set_decoder_self_attn_processors(unet, state: dict, only_decoder: bool = True):
    default_proc = AttnProcessor()
    procs = {}
    for name, module in unet.named_modules():
        if module.__class__.__name__ != "Attention":
            continue
        is_attn1 = (name.endswith("attn1") or ".attn1" in name)
        if not is_attn1:
            procs[f"{name}.processor"] = default_proc
            continue

        if only_decoder:
            targets = state.get("target_blocks", ())
            target = any(tb in name for tb in targets)
        else:
            target = True

        procs[f"{name}.processor"] = DecoderSelfAttnCacheBlend(state, layer_name=name) if target else default_proc

    unet.set_attn_processor(procs if len(procs) else DecoderSelfAttnCacheBlend(state, layer_name="GLOBAL"))