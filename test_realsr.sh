# echo "------------------ LSDIR Dataset ------------------"
# CUDA_VISIBLE_DEVICES=2 python inference.py --task realsr --scale 4 \
#     --chop_size 512 --chop_stride 448 --bs 16  \
#     --config_path configs/realsr_DiT_v3.yaml \
#     --ckpt_path results/2025-11-10-14-52/ckpts/model_23000.pth \
#     -i testdata/LSDIR_Test2K_Center512/lq \
#     -r testdata/LSDIR_Test2K_Center512/gt \
#     -o results/LSDIR_Test2K_Center512

echo "------------------ RealSR Dataset ------------------"
CUDA_VISIBLE_DEVICES=2 python inference.py --task realsr --scale 4 \
    --chop_size 512 --chop_stride 448  \
    --config_path configs/realsr_DiT_v3.yaml \
    --ckpt_path results/2025-11-10-14-52/ckpts/model_23000.pth \
    -i testdata/RealSR  \
    -o results/RealSR

echo "------------------ RealSet65 Dataset ------------------"
CUDA_VISIBLE_DEVICES=2 python inference.py --task realsr --scale 4 \
    --chop_size 512 --chop_stride 448 \
    --config_path configs/realsr_DiT_v3.yaml \
    --ckpt_path results/2025-11-10-14-52/ckpts/model_23000.pth \
    -i testdata/RealSet65 \
    -o results/RealSet65
