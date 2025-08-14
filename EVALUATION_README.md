# LiDAR Diffusion Evaluation Scripts

This directory contains scripts for evaluating LiDAR diffusion model checkpoints.

## Files Overview

1. **`eval_skitti_peisheng.py`** - Original single checkpoint evaluation script
2. **`eval_skitti_single_csv.py`** - Single checkpoint evaluation with CSV export
3. **`eval_skitti_loop.py`** - Multi-checkpoint evaluation with hardcoded paths
4. **`eval_skitti_loop_2.py`** - Multi-checkpoint evaluation with command-line arguments
5. **`lidm/eval/eval_utils_csv.py`** - Modified evaluation utilities that return values
6. **`run_eval_loop.sh`** - Shell script with sleep delay (requires `bc`)
7. **`run_eval_simple.sh`** - Shell script with sleep delay (integer hours only)

## Usage

### Quick Start

To evaluate all checkpoints in a directory after a 2-hour delay:

```bash
./run_eval_simple.sh /path/to/checkpoint/directory 2
```

### Manual Execution

To run the evaluation script directly:

```bash
python eval_skitti_loop_2.py /path/to/checkpoint/directory
```

### Command Line Options

The `eval_skitti_loop_2.py` script supports the following options:

```bash
python eval_skitti_loop_2.py [base_checkpoint_dir] [options]

Required:
  base_checkpoint_dir       Base directory containing checkpoint folders

Optional:
  --reference-folder PATH   Path to ground truth data (default: dataset/range08)
  --data-type TYPE         Data type specification (default: 64)
  --metrics METRIC [...]   Metrics to evaluate (default: mmd jsd frid fsvd fpvd)
  --output-dir PATH        Output directory for CSV files (default: base_dir/evaluation_results)
```

### Examples

1. **Basic usage with 3-hour delay:**
   ```bash
   ./run_eval_simple.sh /nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion 3
   ```

2. **Evaluate specific directory immediately:**
   ```bash
   python eval_skitti_loop_2.py /path/to/checkpoints
   ```

3. **Custom reference folder and metrics:**
   ```bash
   python eval_skitti_loop_2.py /path/to/checkpoints \
     --reference-folder /path/to/ground/truth \
     --metrics mmd jsd frid \
     --output-dir /path/to/results
   ```

4. **Evaluate single checkpoint with CSV export:**
   ```bash
   python eval_skitti_single_csv.py
   ```

## Requirements

- Python packages: `numpy`, `pandas`, `scipy`, `tqdm`
- The LiDAR diffusion model code (lidm module)

Install pandas if not available:
```bash
pip install pandas
```

## Directory Structure

The script expects checkpoint directories to contain a `pointclouds` subfolder with `.txt` files:

```
base_checkpoint_dir/
├── checkpoint_1/
│   └── pointclouds/
│       ├── file1.txt
│       ├── file2.txt
│       └── ...
├── checkpoint_2/
│   └── pointclouds/
│       └── ...
└── ...
```

## Output

The scripts generate:

1. **`evaluation_results_TIMESTAMP.csv`** - Detailed results for each checkpoint
2. **`evaluation_summary_TIMESTAMP.csv`** - Statistical summary (mean, std, min, max, etc.)
3. **Log files** (when using shell scripts) in `logs/` directory

### CSV Columns

- `checkpoint`: Name of the checkpoint folder
- `num_samples`: Number of point cloud pairs evaluated
- `mmd`, `jsd`, `frid`, `fsvd`, `fpvd`: Metric values

## Metrics

- **MMD**: Minimum Matching Distance
- **JSD**: Jensen-Shannon Divergence
- **FRID**: Fréchet Range Image Distance
- **FSVD**: Fréchet Sparse Volume Distance
- **FPVD**: Fréchet Point-based Volume Distance

Lower values are better for: MMD, JSD
Higher values are better for: FRID, FSVD, FPVD (actually, check the literature - FID-based metrics are typically lower=better)

## Shell Script Features

- **Sleep delay**: Configurable delay before starting evaluation
- **Progress indicators**: Shows remaining time during sleep
- **Logging**: Saves all output to timestamped log files
- **Error handling**: Proper exit codes and error messages
- **Validation**: Checks paths and arguments before starting

## Notes

- The evaluation can take a long time for many checkpoints
- Memory usage depends on point cloud size and number of samples
- Failed evaluations are logged and reported in the summary
- Results are saved incrementally, so partial results are preserved if interrupted
