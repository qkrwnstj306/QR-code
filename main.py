# main.py
import torch
from config import RunConfig
from run_aesthetic import run
import os

def main():
    cfg = RunConfig()
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        cfg.device = "cpu"

    img, qr = run(cfg)

    os.makedirs(cfg.paths.outputs_dir, exist_ok=True)
    img.save(os.path.join(cfg.paths.outputs_dir, "aesthetic_qr.png"))
    qr.save(os.path.join(cfg.paths.outputs_dir, "qr_input.png"))
    print("Saved outputs/aesthetic_qr.png and outputs/qr_input.png")

if __name__ == "__main__":
    main()