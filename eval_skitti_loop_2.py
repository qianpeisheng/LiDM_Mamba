import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import argparse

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

    # Find pointclouds subfolder (check direct and nested structure)
    samples_folder = os.path.join(checkpoint_folder, "pointclouds")
    if not os.path.exists(samples_folder):
        # Check one level deeper for nested structure
        nested_found = False
        if os.path.exists(checkpoint_folder):
            try:
                for nested_item in os.listdir(checkpoint_folder):
                    nested_item_path = os.path.join(checkpoint_folder, nested_item)
                    if os.path.isdir(nested_item_path):
                        nested_pointclouds_path = os.path.join(nested_item_path, "pointclouds")
                        if os.path.exists(nested_pointclouds_path):
                            samples_folder = nested_pointclouds_path
                            nested_found = True
                            break
            except Exception as e:
                print(f"⚠️ Error checking nested structure: {e}")

        if not nested_found:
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
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Evaluate multiple LiDAR diffusion checkpoints')
    parser.add_argument('base_checkpoint_dir', type=str,
                       help='Base directory containing checkpoint folders')
    parser.add_argument('--reference-folder', type=str,
                       default="/nas/shijie/canele6/lishijie/stu/shiqi/dataset/range08",
                       help='Path to ground truth point cloud data (default: dataset/range08)')
    parser.add_argument('--data-type', type=str, default='64',
                       help='Data type specification (default: 64)')
    parser.add_argument('--metrics', nargs='+',
                       default=['mmd', 'jsd', 'frid', 'fsvd', 'fpvd'],
                       help='Metrics to evaluate (default: mmd jsd frid fsvd fpvd)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for CSV files (default: base_checkpoint_dir/evaluation_results)')

    args = parser.parse_args()

    # Configuration
    data = args.data_type
    metrics = args.metrics
    reference_folder = args.reference_folder
    base_checkpoint_dir = os.path.abspath(args.base_checkpoint_dir)

    # Output directory for CSV files
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        output_dir = os.path.join(base_checkpoint_dir, "evaluation_results")
    os.makedirs(output_dir, exist_ok=True)

    print(f"🔍 Searching for checkpoint folders in: {base_checkpoint_dir}")
    print(f"📊 Reference data folder: {reference_folder}")
    print(f"📈 Metrics to evaluate: {metrics}")
    print(f"💾 Results will be saved to: {output_dir}")

    # Validate input directory
    if not os.path.exists(base_checkpoint_dir):
        print(f"❌ Error: Base checkpoint directory does not exist: {base_checkpoint_dir}")
        return 1

    if not os.path.exists(reference_folder):
        print(f"❌ Error: Reference folder does not exist: {reference_folder}")
        return 1

    # Find all checkpoint folders (subfolders starting with "epoch" containing 'pointclouds' subfolder)
    checkpoint_folders = []
    epoch_folders_found = []

    for item in os.listdir(base_checkpoint_dir):
        item_path = os.path.join(base_checkpoint_dir, item)
        if os.path.isdir(item_path):
            # Check if the folder name starts with "epoch"
            if item.lower().startswith("epoch"):
                epoch_folders_found.append(item)
                # First check direct pointclouds folder
                pointclouds_path = os.path.join(item_path, "pointclouds")
                if os.path.exists(pointclouds_path):
                    checkpoint_folders.append(item_path)
                else:
                    # Check one level deeper (nested structure like epoch=epoch=000149/epoch=epoch=000149/pointclouds)
                    nested_found = False
                    for nested_item in os.listdir(item_path):
                        nested_item_path = os.path.join(item_path, nested_item)
                        if os.path.isdir(nested_item_path):
                            nested_pointclouds_path = os.path.join(nested_item_path, "pointclouds")
                            if os.path.exists(nested_pointclouds_path):
                                checkpoint_folders.append(nested_item_path)
                                nested_found = True
                                break

                    if not nested_found:
                        print(f"⚠️ Warning: Epoch folder '{item}' found but no 'pointclouds' subfolder (checked nested levels)")

    print(f"🔍 Found {len(epoch_folders_found)} epoch folders: {epoch_folders_found}")
    checkpoint_folders.sort()
    print(f"📂 Found {len(checkpoint_folders)} valid checkpoint folders:")
    for folder in checkpoint_folders:
        print(f"   • {os.path.basename(folder)}")

    if not checkpoint_folders:
        print("❌ No checkpoint folders found!")
        print("💡 Make sure your base directory contains subfolders starting with 'epoch' that have 'pointclouds' subfolders")
        return 1

    # Evaluate all checkpoints
    all_results = []
    failed_checkpoints = []

    print(f"\n🚀 Starting evaluation of {len(checkpoint_folders)} checkpoints...")
    start_time = datetime.now()

    for i, checkpoint_folder in enumerate(checkpoint_folders, 1):
        print(f"\n{'='*60}")
        print(f"📋 Processing {i}/{len(checkpoint_folders)}: {os.path.basename(checkpoint_folder)}")
        print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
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

        # Calculate total time
        end_time = datetime.now()
        total_time = end_time - start_time

        # Print summary
        print(f"\n📈 EVALUATION SUMMARY")
        print(f"{'='*50}")
        print(f"Total checkpoints processed: {len(all_results)}")
        print(f"Failed checkpoints: {len(failed_checkpoints)}")
        print(f"Total evaluation time: {total_time}")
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
        print(f"⏰ Finished at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")

        return 0

    else:
        print("\n❌ No successful evaluations. Check your data paths and checkpoint folders.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
