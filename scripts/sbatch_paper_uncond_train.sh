#!/bin/bash
#SBATCH -t 48:00:00
#SBATCH --gpus 4
#SBATCH -p 3d
#SBATCH --qos large
#SBATCH -J paper_uncond
#SBATCH --nodelist=canele6
#SBATCH --output=/nas/shijie/canele6/lishijie/stu/shiqi/logs_peisheng/%x-%j.out
#SBATCH --error=/nas/shijie/canele6/lishijie/stu/shiqi/logs_peisheng/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=qianp@i2r.a-star.edu.sg

echo "=== PAPER'S ORIGINAL UNET UNCONDITIONAL TRAINING ==="
echo "Starting at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"

source /home/stu_ren_shiqi/miniconda3/etc/profile.d/conda.sh # 加载 conda 环境

conda activate /nas/shijie/canele6/lishijie/stu/shiqi/conda/lidar_diffusion

# ==== 设置环境变量 ====
export ENV_PATH="/nas/shijie/canele6/lishijie/stu/shiqi/conda/lidar_diffusion"
export CONDA_PREFIX="$ENV_PATH"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

# ==== 可选：加入 CUDA 库路径（如果用 GPU） ====
export LD_LIBRARY_PATH="/usr/local/cuda-12.5/lib64:$LD_LIBRARY_PATH"

# ==== GPU Memory Monitoring Function ====
monitor_gpu_memory() {
    while true; do
        echo "=== GPU Memory Status at $(date) ==="
        nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
        echo "=== Detailed Memory Info ==="
        nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits | \
        awk -F, '{printf "Used: %d MB, Free: %d MB, Total: %d MB, Usage: %.1f%%\n", $1, $2, $3, ($1/$3)*100}'
        echo "============================================"
        sleep 300  # Monitor every 5 minutes (300 seconds)
    done
}

# Check initial GPU status
echo "=== Initial GPU Status ==="
nvidia-smi
python -c "import torch; print('CUDA Available:', torch.cuda.is_available())"
python -c "import torch; print('CUDA Device Count:', torch.cuda.device_count())"

# Start GPU monitoring in background
monitor_gpu_memory &
MONITOR_PID=$!

# Function to cleanup monitoring on exit
cleanup() {
    echo "=== Cleaning up GPU monitoring ==="
    kill $MONITOR_PID 2>/dev/null
    wait $MONITOR_PID 2>/dev/null
    echo "=== Final GPU Status ==="
    nvidia-smi
    echo "=== Job completed at: $(date) ==="
}

# Set trap to cleanup on script exit
trap cleanup EXIT

# Change to project directory
cd /nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion

# Print configuration info
echo "=== Training Configuration ==="
echo "Model: Paper's Original UNet"
echo "Task: Unconditional LiDAR Generation"
echo "Config: configs/lidar_diffusion/kitti/uncond_c2_p4.yaml"
echo "GPUs: 0,1,2,3"
echo "Expected Results: FRID=125.1, FSVD=38.8, FPVD=29.0"
echo "=============================="

# Verify config file exists
if [ ! -f "configs/lidar_diffusion/kitti/uncond_c2_p4.yaml" ]; then
    echo "ERROR: Config file not found: configs/lidar_diffusion/kitti/uncond_c2_p4.yaml"
    echo "Available configs in configs/:"
    find configs/ -name "*.yaml" | head -10
    exit 1
fi

# Verify autoencoder checkpoint exists
if [ ! -f "models/first_stage_models/kitti/f_c2_p4_wo_logscale/model.ckpt" ]; then
    echo "ERROR: Autoencoder checkpoint not found: models/first_stage_models/kitti/f_c2_p4_wo_logscale/model.ckpt"
    echo "Available autoencoders:"
    find models/first_stage_models/kitti/ -name "*.ckpt" | head -5
    exit 1
fi

# Start training
echo "=== Starting Paper's Original UNet Training ==="
echo "Command: CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py -b configs/lidar_diffusion/kitti/uncond_c2_p4.yaml -t --gpus 0,1,2,3"

CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
    -b configs/lidar_diffusion/kitti/uncond_c2_p4.yaml \
    -t --gpus 0,1,2,3

# Check if training completed successfully
if [ $? -eq 0 ]; then
    echo "=== Training completed successfully! ==="
    echo "=== Finding latest checkpoint ==="
    LATEST_LOG_DIR=$(ls -td logs/*/ | head -1)
    echo "Latest experiment directory: $LATEST_LOG_DIR"
    
    if [ -d "$LATEST_LOG_DIR" ]; then
        echo "Checkpoints in latest experiment:"
        find "$LATEST_LOG_DIR" -name "*.ckpt" | tail -5
        
        # Run evaluation if last checkpoint exists
        LAST_CKPT=$(find "$LATEST_LOG_DIR" -name "last.ckpt" | head -1)
        if [ -f "$LAST_CKPT" ]; then
            echo "=== Running evaluation on trained model ==="
            echo "Checkpoint: $LAST_CKPT"
            
            CUDA_VISIBLE_DEVICES=0 python scripts/sample.py \
                -d kitti \
                -r "$LAST_CKPT" \
                -n 2000 --eval
                
            echo "=== Evaluation completed! ==="
        else
            echo "WARNING: last.ckpt not found in $LATEST_LOG_DIR"
        fi
    fi
else
    echo "=== Training failed with exit code $? ==="
    echo "Check the error logs above for details"
fi

echo "=== Job finished at: $(date) ==="