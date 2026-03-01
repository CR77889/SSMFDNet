import argparse
import yaml
import math
import torch
import torch.nn as nn
import sys
import os

ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from basicsr.models.archs.SSMFDNet_arch import (
    SSMFDNet,   
    CGSSM,
    FSF,
)

TOTAL_FLOPs = 0.0


def compute_num_params(model, text=False):
    total = sum(p.numel() for p in model.parameters())
    return f"{total / 1e6:.3f}M" if text else total


def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False):
    flops = 9 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops


def conv_hook(module, inp, out):
    global TOTAL_FLOPs
    x = inp[0]
    y = out
    if x is None or y is None:
        return
    if x.dim() != 4 or y.dim() != 4:
        return
    B, Cin, _, _ = x.shape
    B2, Cout, Hout, Wout = y.shape
    if B != B2:
        return
    Kh, Kw = module.kernel_size
    groups = module.groups
    flops = B * Cout * Hout * Wout * (Cin // groups) * Kh * Kw
    TOTAL_FLOPs += flops


def linear_hook(module, inp, out):
    global TOTAL_FLOPs
    x = inp[0]
    if x is None or x.dim() < 2:
        return
    in_features = module.in_features
    out_features = module.out_features
    if in_features == 0:
        return
    batch_all = x.numel() // in_features
    flops = batch_all * in_features * out_features
    TOTAL_FLOPs += flops


def ss2d_hook(module: CGSSM, inp, out):
    global TOTAL_FLOPs
    x = inp[0]  
    if x is None or x.dim() != 4:
        return
    B, H, W, _ = x.shape
    L = H * W

    d_inner = getattr(module, "d_inner", None)
    d_state = getattr(module, "d_state", None)
    if d_inner is None or d_state is None:
        return

    mode = str(getattr(module, "scan_mode", "")).lower()
    if mode in ["4dir", "four", "four_dir", "4"]:
        K = 4
    elif mode in ["5dir", "five", "five_dir", "5"]:
        K = 5
    else:
        K = int(getattr(module, "max_dirs", 3))

    D_eff = int(d_inner) * int(K)
    flops = flops_selective_scan_fn(B=B, L=L, D=D_eff, N=int(d_state), with_D=True, with_Z=False)
    TOTAL_FLOPs += flops


def spectral_hook(module: FSF, inp, out):
    global TOTAL_FLOPs
    x = inp[0]
    if x is None or x.dim() != 4:
        return
    B, C, H, W = x.shape
    L = H * W
    flops_fft = 10.0 * B * C * L * math.log2(L + 1.0)
    TOTAL_FLOPs += flops_fft


def register_hooks(model):
    hooks = []
    for _, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, CGSSM):
            hooks.append(m.register_forward_hook(ss2d_hook))
        elif isinstance(m, FSF):
            hooks.append(m.register_forward_hook(spectral_hook))
    return hooks


def main():
    global TOTAL_FLOPs

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="yml path, e.g. options/XXX.yml")
    parser.add_argument("--var", action="store_true", default=False,
                        help="False: 256x256, True: 32x32 -> 1024x1024 step=2x")
    parser.add_argument("--simple", action="store_true", default=False,
                        help="Simplified output, full model won't be printed.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    various = args.var
    simple_output = args.simple
    current_resolution = 32 if various else 256

    with open(args.config, "r") as f:
        opt = yaml.load(f, Loader=yaml.FullLoader)
    ng = opt["network_g"]

    C_in = int(ng.get("inp_channels", 3))

    model = SSMFDNet(
        inp_channels=ng.get("inp_channels", 3),
        out_channels=ng.get("out_channels", 3),
        dim=ng.get("dim", 40),
        num_blocks=tuple(ng.get("num_blocks", [2, 4, 4])),
        spectral_num_blocks=tuple(ng.get("spectral_num_blocks", [1, 2, 2, 4])),
        num_refinement_blocks=ng.get("num_refinement_blocks", 4),
        ffn_expansion_factor=ng.get("ffn_expansion_factor", 2),
        bias=ng.get("bias", False),
        LayerNorm_type=ng.get("LayerNorm_type", "BiasFree"),
        dual_pixel_task=ng.get("dual_pixel_task", False),
    ).to(device)
    model.eval()

    if not simple_output:
        print(f"\nmodel: #struct={model}")
    print(f"model: #params={compute_num_params(model, text=True)}")
    print(f"[Device] {device}")
    print(f"[Input ] (1, {C_in}, {current_resolution}, {current_resolution})")

    while True:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        x = torch.randn(1, C_in, current_resolution, current_resolution, device=device)

        hooks = register_hooks(model)

        TOTAL_FLOPs = 0.0
        with torch.no_grad():
            _ = model(x)

        for h in hooks:
            h.remove()

        print(f"\nCurrent resolution : {current_resolution} x {current_resolution}")
        print(f"Total : {TOTAL_FLOPs / 1e9:.2f} GFLOPs ")
        if device == "cuda":
            print(f"Max memory allocated : {torch.cuda.max_memory_allocated() / (1024**2):.2f} MB")

        if not various:
            break
        current_resolution *= 2

    print("\nDone")


if __name__ == "__main__":
    main()