#!/bin/bash

# UNet-Mamba4 Experiments Runner Script
# This script provides commands to reproduce paper results and train UNet-Mamba4 variants

# Set environment
ENV_PATH="/nas/shijie/canele6/lishijie/stu/shiqi/conda/lidar_diffusion"
PROJECT_DIR="/nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion"

echo "==================================================================="
echo "UNet-Mamba4 LiDAR Diffusion Experiments"
echo "==================================================================="

# Function to activate environment and set directory
setup_env() {
    echo "Setting up environment..."
    source "${ENV_PATH}/bin/activate"
    cd "${PROJECT_DIR}"
    echo "Environment activated and moved to project directory"
}

# Function to reproduce paper results
reproduce_paper_results() {
    echo ""
    echo "=== REPRODUCING PAPER RESULTS ==="
    
    echo ""
    echo "1. Unconditional LiDAR Generation (Expected: FRID=125.1, FSVD=38.8, FPVD=29.0)"
    echo "CUDA_VISIBLE_DEVICES=0 python scripts/sample.py -d kitti -r models/lidm/kitti/uncond_wo_logscale/model.ckpt -n 2000 --eval"
    
    echo ""
    echo "2. Semantic-Map-to-LiDAR (Expected: FRID=11.8, FSVD=19.1)"
    echo "CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py -r models/lidm/kitti/sem2lidar/model.ckpt -d kitti --eval"
    
    echo ""
    echo "3. Camera-to-LiDAR (Expected: FRID=38.9, FSVD=32.1)"
    echo "CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py -r models/lidm/kitti/cam2lidar/model.ckpt -d kitti --eval"
}

# Function to train UNet-Mamba4 models
train_mamba4_models() {
    echo ""
    echo "=== TRAINING UNET-MAMBA4 MODELS ==="
    
    echo ""
    echo "1. UNet-Mamba4 Unconditional Training"
    echo "CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py -b configs/mamba4_uncond_kitti.yaml -t --gpus 0,1,2,3"
    
    echo ""
    echo "2. UNet-Mamba4 Semantic Conditional Training"
    echo "CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py -b configs/mamba4_semantic_kitti.yaml -t --gpus 0,1,2,3"
    
    echo ""
    echo "3. UNet-Mamba4 Camera Conditional Training"
    echo "CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py -b configs/mamba4_camera_kitti.yaml -t --gpus 0,1,2,3"
}

# Function to evaluate trained models
evaluate_trained_models() {
    echo ""
    echo "=== EVALUATING TRAINED MODELS ==="
    
    echo ""
    echo "Replace [EXPERIMENT_NAME] with your actual experiment directory name:"
    echo ""
    echo "1. Evaluate UNet-Mamba4 Unconditional"
    echo "CUDA_VISIBLE_DEVICES=0 python scripts/sample.py -d kitti -r logs/[EXPERIMENT_NAME]/checkpoints/last.ckpt -n 2000 --eval"
    
    echo ""
    echo "2. Evaluate UNet-Mamba4 Semantic Conditional"
    echo "CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py -r logs/[EXPERIMENT_NAME]/checkpoints/last.ckpt -d kitti --eval"
    
    echo ""
    echo "3. Evaluate UNet-Mamba4 Camera Conditional"
    echo "CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py -r logs/[EXPERIMENT_NAME]/checkpoints/last.ckpt -d kitti --eval"
}

# Function to show help
show_help() {
    echo ""
    echo "=== USAGE ==="
    echo "bash scripts/run_mamba4_experiments.sh [OPTION]"
    echo ""
    echo "Options:"
    echo "  reproduce    - Show commands to reproduce paper results"
    echo "  train        - Show commands to train UNet-Mamba4 models"
    echo "  evaluate     - Show commands to evaluate trained models"
    echo "  setup        - Setup environment and navigate to project directory"
    echo "  help         - Show this help message"
    echo ""
    echo "Examples:"
    echo "  bash scripts/run_mamba4_experiments.sh setup"
    echo "  bash scripts/run_mamba4_experiments.sh reproduce"
    echo "  bash scripts/run_mamba4_experiments.sh train"
    echo ""
    echo "For detailed documentation, see CLAUDE.md"
}

# Function to run specific experiment
run_experiment() {
    local experiment=$1
    local gpu_devices=${2:-"0,1,2,3"}
    
    setup_env
    
    case $experiment in
        "uncond-paper")
            echo "Running paper's unconditional evaluation..."
            CUDA_VISIBLE_DEVICES=0 python scripts/sample.py -d kitti -r models/lidm/kitti/uncond_wo_logscale/model.ckpt -n 2000 --eval
            ;;
        "semantic-paper")
            echo "Running paper's semantic evaluation..."
            CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py -r models/lidm/kitti/sem2lidar/model.ckpt -d kitti --eval
            ;;
        "camera-paper")
            echo "Running paper's camera evaluation..."
            CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py -r models/lidm/kitti/cam2lidar/model.ckpt -d kitti --eval
            ;;
        "uncond-train")
            echo "Training UNet-Mamba4 unconditional model..."
            CUDA_VISIBLE_DEVICES=$gpu_devices python main.py -b configs/mamba4_uncond_kitti.yaml -t --gpus $gpu_devices
            ;;
        "semantic-train")
            echo "Training UNet-Mamba4 semantic conditional model..."
            CUDA_VISIBLE_DEVICES=$gpu_devices python main.py -b configs/mamba4_semantic_kitti.yaml -t --gpus $gpu_devices
            ;;
        "camera-train")
            echo "Training UNet-Mamba4 camera conditional model..."
            CUDA_VISIBLE_DEVICES=$gpu_devices python main.py -b configs/mamba4_camera_kitti.yaml -t --gpus $gpu_devices
            ;;
        *)
            echo "Unknown experiment: $experiment"
            show_help
            ;;
    esac
}

# Main script logic
case $1 in
    "reproduce")
        reproduce_paper_results
        ;;
    "train")
        train_mamba4_models
        ;;
    "evaluate")
        evaluate_trained_models
        ;;
    "setup")
        setup_env
        ;;
    "help"|"--help"|"-h")
        show_help
        ;;
    "run")
        run_experiment $2 $3
        ;;
    "")
        show_help
        ;;
    *)
        echo "Unknown option: $1"
        show_help
        ;;
esac

echo ""
echo "==================================================================="
echo "For more information, see CLAUDE.md documentation"
echo "==================================================================="