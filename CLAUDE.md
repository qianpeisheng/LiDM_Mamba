# LiDAR Diffusion with UNet-Mamba Models

This repository contains a modified version of the LiDAR Diffusion codebase with UNet-Mamba model implementations. Originally designed for text-conditioned LiDAR generation, this version now supports the original LiDAR Diffusion tasks using advanced UNet-Mamba architectures.

## Environment Setup

### Conda Environment
The conda environment is located at:
```bash
/nas/shijie/canele6/lishijie/stu/shiqi/conda/lidar_diffusion
```

**Activate environment:**
```bash
conda activate /nas/shijie/canele6/lishijie/stu/shiqi/conda/lidar_diffusion
cd /nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion
```

## Dataset Organization

### Data Locations
- **Main dataset directory**: `/nas/shijie/canele6/lishijie/stu/shiqi/dataset`
- **KITTI-360**: `/nas/shijie/canele6/lishijie/stu/shiqi/dataset/Kitti-360/`
- **SemanticKITTI**: `/nas/shijie/canele6/lishijie/stu/shiqi/dataset/SemanticKITTI/` (inferred from data structure)
- **Range data**: `/nas/shijie/canele6/lishijie/stu/shiqi/dataset/range08/` (preprocessed range images)

### Dataset Configuration
The codebase uses range image representation (64x1024) with:
- **FOV**: [3°, -25°] (vertical field of view)
- **Depth range**: [1.0, 56.0] meters
- **Resolution**: 1 meter per pixel
- **Channels**: 1 (depth + intensity)

## UNet-Mamba Architecture

This codebase implements four variants of UNet-Mamba models in `lidm/modules/diffusion/openaimodel.py`:

### UNet_Mamba4 Variants

#### 1. UNet_Mamba4_V1 - Stage-Aware Processing
- **Philosophy**: MambaVision-inspired stage-aware architecture
- **Early stages**: Conv-heavy for local feature extraction
- **Later stages**: Mamba-heavy for global context modeling
- **Best for**: Balanced local-global modeling

#### 2. UNet_Mamba4_V2 - MambaVision Integration  
- **Philosophy**: Direct MambaVision layer integration
- **Features**: Hybrid Mamba-Transformer blocks
- **Middle stages**: Mix of Mamba and Transformer layers
- **Best for**: Complex conditional generation tasks

#### 3. UNet_Mamba4_V3 - Bidirectional Mamba
- **Philosophy**: Bidirectional processing with local-global fusion
- **Features**: Forward + backward Mamba scanning
- **Architecture**: Local conv features + global Mamba features
- **Best for**: Enhanced feature representation

#### 4. UNet_Mamba4_Hybrid - Combined Approach
- **Philosophy**: Adaptive combination of all three approaches
- **Early stages**: Stage-aware processing (V1)
- **Bottleneck**: MambaVision layers (V2)  
- **Later stages**: Bidirectional Mamba (V3)
- **Best for**: Maximum flexibility and performance

### Key Configuration Parameters

```yaml
diff_model_config:
  target: lidm.modules.diffusion.openaimodel.UNet_Mamba4_Hybrid
  params:
    # Core UNet parameters
    image_size: [16, 128]      # Latent space size
    in_channels: 8             # Autoencoder latent channels
    out_channels: 8
    model_channels: 256        # Base channel width
    num_res_blocks: 2
    channel_mult: [1, 2, 4]    # Multi-scale channels
    attention_resolutions: [4, 8]
    
    # Mamba-specific parameters
    mamba_d_state: 16          # Mamba state dimension
    mamba_expand: 2            # Mamba expansion factor
    
    # Hybrid-specific parameters (UNet_Mamba4_Hybrid only)
    stage_ratios: [0.25, 0.5, 0.25]  # Conv/Mixed/Mamba stage ratios
    transformer_blocks: [0, 2, 4]     # Transformer blocks per stage
```

## Reproducing Paper Results

### Pretrained Models Available

#### Autoencoders
- **f_c2_p4**: `models/first_stage_models/kitti/f_c2_p4/model.ckpt`
- **f_c2_p4_wo_logscale**: `models/first_stage_models/kitti/f_c2_p4_wo_logscale/model.ckpt`

#### LiDAR Diffusion Models  
- **Unconditional**: `models/lidm/kitti/uncond_wo_logscale/model.ckpt`
- **Semantic-to-LiDAR**: `models/lidm/kitti/sem2lidar/model.ckpt` 
- **Camera-to-LiDAR**: `models/lidm/kitti/cam2lidar/model.ckpt`

### Expected Paper Results

| Task | FRID(↓) | FSVD(↓) | FPVD(↓) |
|------|---------|---------|---------|
| Unconditional | 125.1 | 38.8 | 29.0 |
| Semantic-to-LiDAR | 11.8 | 19.1 | - |
| Camera-to-LiDAR | 38.9 | 32.1 | - |

## Experiments

### 1. Unconditional LiDAR Generation

**Reproduce paper results:**
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample.py \
  -d kitti \
  -r models/lidm/kitti/uncond_wo_logscale/model.ckpt \
  -n 2000 --eval
```

**Train UNet-Mamba4 version:**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
  -b configs/mamba4_uncond_kitti.yaml \
  -t --gpus 0,1,2,3
```

**Evaluate trained model:**
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample.py \
  -d kitti \
  -r logs/[experiment_name]/checkpoints/last.ckpt \
  -n 2000 --eval
```

### 2. Semantic-Map-to-LiDAR Generation

**Reproduce paper results:**
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py \
  -r models/lidm/kitti/sem2lidar/model.ckpt \
  -d kitti --eval
```

**Train UNet-Mamba4 version:**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
  -b configs/mamba4_semantic_kitti.yaml \
  -t --gpus 0,1,2,3
```

### 3. Camera-to-LiDAR Generation

**Reproduce paper results:**
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sample_cond.py \
  -r models/lidm/kitti/cam2lidar/model.ckpt \
  -d kitti --eval
```

**Train UNet-Mamba4 version:**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python main.py \
  -b configs/mamba4_camera_kitti.yaml \
  -t --gpus 0,1,2,3
```

## Training Configuration

### General Training Parameters
- **Batch size**: 8-16 (depending on GPU memory)
- **Learning rate**: 1e-6 to 2e-6  
- **Timesteps**: 1000 (DDPM)
- **Epochs**: 200-500 for convergence
- **GPU**: Multi-GPU supported (0,1,2,3)

### Autoencoder Setup
All experiments use the pretrained `f_c2_p4_wo_logscale` autoencoder:
- **Compression**: 64x1024 → 16x128 (latent space)
- **Channels**: 1 → 8 (latent channels)
- **Architecture**: VQ-GAN style with compression ratio 32x

## Evaluation Metrics

The codebase includes comprehensive evaluation in `lidm/eval/`:

### Perceptual Metrics (Recommended)
- **FRID**: Fréchet Range Image Distance
- **FSVD**: Fréchet Sparse Volume Distance  
- **FPVD**: Fréchet Point-based Volume Distance

### Statistical Metrics
- **JSD**: Jensen-Shannon Divergence
- **MMD**: Minimum Matching Distance

### Distance Metrics (Reconstruction only)
- **CD**: Chamfer Distance
- **EMD**: Earth Mover's Distance

## File Structure

```
/nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion/
├── CLAUDE.md                           # This documentation
├── main.py                             # Training script
├── configs/                            # Configuration files
│   ├── mamba4_uncond_kitti.yaml       # Unconditional config
│   ├── mamba4_semantic_kitti.yaml     # Semantic conditional config
│   └── mamba4_camera_kitti.yaml       # Camera conditional config
├── scripts/
│   ├── sample.py                       # Unconditional sampling
│   ├── sample_cond.py                  # Conditional sampling
│   └── run_mamba4_experiments.sh      # Batch experiment runner
├── lidm/                               # Main source code
│   ├── models/                         # Model definitions
│   ├── modules/diffusion/
│   │   └── openaimodel.py             # UNet-Mamba implementations
│   ├── data/                           # Dataset loaders
│   └── eval/                           # Evaluation toolbox
├── models/                             # Pretrained models
│   ├── first_stage_models/kitti/      # Autoencoders
│   └── lidm/kitti/                    # Diffusion models
└── checkpoints/                        # Training checkpoints
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in config files
   - Use fewer GPUs: `--gpus 0,1` instead of `--gpus 0,1,2,3`

2. **Dataset Path Errors**
   - Verify dataset paths in config files match actual locations
   - Check that `./dataset/` symlink points to correct location

3. **Missing Dependencies**
   - Ensure mamba-ssm is installed: `pip install mamba-ssm`
   - Check that all required packages are in conda environment

4. **Checkpoint Loading Issues**
   - Verify checkpoint paths are correct
   - Use `strict=False` loading if architecture slightly differs

### Performance Tips

1. **Training Speed**
   - Use mixed precision: `use_fp16: true` in configs
   - Enable gradient checkpointing for memory efficiency
   - Use larger batch sizes when possible

2. **Memory Optimization**
   - Reduce `model_channels` from 256 to 128 if needed
   - Lower `mamba_expand` from 2 to 1.5
   - Use `attention_resolutions: [4]` instead of `[4, 8]`

## Contact

For questions about this modified codebase or UNet-Mamba implementations, refer to:
- Original LiDAR Diffusion paper: [arxiv.org/abs/2404.00815](https://arxiv.org/abs/2404.00815)
- MambaVision paper for architectural inspiration
- Mamba State Space Models: [github.com/state-spaces/mamba](https://github.com/state-spaces/mamba)