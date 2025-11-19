# !/bin/bash

# Train DiT-SR baseline model
# CUDA_VISIBLE_DEVICES=3 torchrun --standalone --nproc_per_node=1 --nnodes=1 main.py --cfg_path configs/realsr_DiT_Lite.yaml --save_dir results/

# Train DiT-SR v2 model with diffattn
# CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nproc_per_node=1 --nnodes=1 main.py --cfg_path configs/realsr_DiT_v2.yaml --save_dir results/

# Train DiT-SR v3 model with diffattn
CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nproc_per_node=1 --nnodes=1 main.py --cfg_path configs/realsr_DiT_v3.yaml --save_dir results/ --resume results/2025-11-10-14-52/ckpts/model_23000.pth