import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import glob

# Add the project path to import lidm modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lidm.eval.eval_utils_csv import evaluate_with_results

def evaluate_checkpoint_folder(reference_folder, checkpoint_folder, data, metrics):
    """
    Evaluate a single checkpoint folder against reference data.

    Args:
        reference_folder: Path to ground truth point cloud data
        checkpoint_folder: Path to generated point cloud data (one checkpoint)
        data: Data type specification
        metrics: List of metrics to evaluate

    Returns:
        dict: Dictionary with evaluation results
    """
    print(f"\n🔍 Evaluating checkpoint: {os.path.basename(checkpoint_folder)}")

    # Find pointclouds subfolder
    samples_folder = os.path.join(checkpoint_folder, "pointclouds")
    if not os.path.exists(samples_folder):
        print(f"⚠️ Warning: No 'pointclouds' folder found in {checkpoint_folder}")
        return None

    # Get sample files
    samples_files = sorted([f for f in os.listdir(samples_folder) if f.endswith(".txt")])
    if not samples_files:
        print(f"⚠️ Warning: No .txt files found in {samples_folder}")
        return None

    print(f"📁 Found {len(samples_files)} point cloud files")

    # Load point cloud data
    reference_pcds = []
    samples_pcds = []

    for samp_file in samples_files:
        ref_path = os.path.join(reference_folder, samp_file)
        samp_path = os.path.join(samples_folder, samp_file)

        if not os.path.exists(ref_path):
            print(f"⚠️ Warning: {samp_file} not found in reference, skipping...")
            continue

        # Load point cloud data
        try:
            ref_pcd = np.loadtxt(ref_path)
            samp_pcd = np.loadtxt(samp_path)
            samp_pcd = samp_pcd[:, :3]  # Ensure shape (M, 3)

            reference_pcds.append(ref_pcd)
            samples_pcds.append(samp_pcd)
        except Exception as e:
            print(f"⚠️ Error loading {samp_file}: {e}")
            continue

    if not reference_pcds:
        print(f"⚠️ No valid point cloud pairs found for {checkpoint_folder}")
        return None

    print(f"🎯 Computing metrics for {len(reference_pcds)} point cloud pairs...")

    # Evaluate metrics
    try:
        results = evaluate_with_results(reference_pcds, samples_pcds, metrics, data)
        results['checkpoint'] = os.path.basename(checkpoint_folder)
        results['num_samples'] = len(reference_pcds)
        return results
    except Exception as e:
        print(f"❌ Error evaluating {checkpoint_folder}: {e}")
        return None


def main():
    # Configuration
    data = '64'  # specify data type to evaluate
    metrics = ['mmd', 'jsd', 'frid', 'fsvd', 'fpvd']  # specify metrics to evaluate

    # 📌 Set paths
    reference_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/dataset/range08"  # Ground truth data
    base_checkpoint_dir = "/nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion/2025-07-04T11-32-43_config_mamba_unet_expand_1_rand_aug"  # Directory containing checkpoint folders

    # Output directory for CSV files
    output_dir = os.path.join(base_checkpoint_dir, "evaluation_results")
    os.makedirs(output_dir, exist_ok=True)

    print(f"🔍 Searching for checkpoint folders in: {base_checkpoint_dir}")
    print(f"📊 Reference data folder: {reference_folder}")
    print(f"📈 Metrics to evaluate: {metrics}")
    print(f"💾 Results will be saved to: {output_dir}")

    # Find all checkpoint folders (folders containing 'pointclouds' subfolder)
    checkpoint_folders = []
    for item in os.listdir(base_checkpoint_dir):
        item_path = os.path.join(base_checkpoint_dir, item)
        if os.path.isdir(item_path):
            pointclouds_path = os.path.join(item_path, "pointclouds")
            if os.path.exists(pointclouds_path):
                checkpoint_folders.append(item_path)

    checkpoint_folders.sort()
    print(f"\n📂 Found {len(checkpoint_folders)} checkpoint folders:")
    for folder in checkpoint_folders:
        print(f"   • {os.path.basename(folder)}")

    if not checkpoint_folders:
        print("❌ No checkpoint folders found!")
        return

    # Evaluate all checkpoints
    all_results = []
    failed_checkpoints = []

    for i, checkpoint_folder in enumerate(checkpoint_folders, 1):
        print(f"\n{'='*60}")
        print(f"📋 Processing {i}/{len(checkpoint_folders)}: {os.path.basename(checkpoint_folder)}")
        print(f"{'='*60}")

        result = evaluate_checkpoint_folder(reference_folder, checkpoint_folder, data, metrics)
        if result is not None:
            all_results.append(result)
            print(f"✅ Successfully evaluated {os.path.basename(checkpoint_folder)}")
        else:
            failed_checkpoints.append(os.path.basename(checkpoint_folder))
            print(f"❌ Failed to evaluate {os.path.basename(checkpoint_folder)}")

    # Save results to CSV
    if all_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create DataFrame
        df = pd.DataFrame(all_results)

        # Reorder columns to put checkpoint info first
        cols = ['checkpoint', 'num_samples'] + [col for col in df.columns if col not in ['checkpoint', 'num_samples']]
        df = df[cols]

        # Save detailed results
        csv_path = os.path.join(output_dir, f"evaluation_results_{timestamp}.csv")
        df.to_csv(csv_path, index=False, float_format='%.6f')
        print(f"\n💾 Detailed results saved to: {csv_path}")

        # Save summary statistics
        summary_stats = df[metrics].describe()
        summary_path = os.path.join(output_dir, f"evaluation_summary_{timestamp}.csv")
        summary_stats.to_csv(summary_path, float_format='%.6f')
        print(f"📊 Summary statistics saved to: {summary_path}")

        # Print summary
        print(f"\n📈 EVALUATION SUMMARY")
        print(f"{'='*50}")
        print(f"Total checkpoints processed: {len(all_results)}")
        print(f"Failed checkpoints: {len(failed_checkpoints)}")
        if failed_checkpoints:
            print(f"Failed: {', '.join(failed_checkpoints)}")

        print(f"\n📊 METRIC SUMMARY:")
        for metric in metrics:
            if metric in df.columns:
                mean_val = df[metric].mean()
                std_val = df[metric].std()
                best_idx = df[metric].idxmin() if metric in ['cd', 'emd', 'mmd', 'jsd'] else df[metric].idxmax()
                best_checkpoint = df.loc[best_idx, 'checkpoint']
                best_val = df.loc[best_idx, metric]
                print(f"{metric.upper():>6}: μ={mean_val:.6f} ± {std_val:.6f} | Best: {best_val:.6f} ({best_checkpoint})")

        print(f"\n✅ Evaluation completed successfully!")
        print(f"📁 All results saved in: {output_dir}")

    else:
        print("\n❌ No successful evaluations. Check your data paths and checkpoint folders.")


if __name__ == "__main__":
    main()
