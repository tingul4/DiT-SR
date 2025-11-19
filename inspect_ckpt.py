import torch
import sys

ckpt_path = "/raid/danielchen/DiT-SR/results/2025-11-10-14-52/ckpts/model_23000.pth"
try:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"Keys in checkpoint: {ckpt.keys()}")
    if "iters_start" in ckpt:
        print(f"iters_start: {ckpt['iters_start']}")
    else:
        print("iters_start not found in checkpoint")
    if "epoch_start" in ckpt:
        print(f"epoch_start: {ckpt['epoch_start']}")
    else:
        print("epoch_start not found in checkpoint")
    if "log_step" in ckpt:
        print(f"log_step: {ckpt['log_step']}")
    if "log_step_img" in ckpt:
        print(f"log_step_img: {ckpt['log_step_img']}")
    # if "state_dict" in ckpt:
    #     print(f"state_dict: {ckpt['state_dict']}")
    if "amp_scaler" in ckpt:
        print(f"amp_scaler: {ckpt['amp_scaler']}")
    
except Exception as e:
    print(f"Error loading checkpoint: {e}")
