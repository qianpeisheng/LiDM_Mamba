import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

# Add the project path to import lidm modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lidm.eval.eval_utils_csv import evaluate_with_results

def main():
    data = '64'  # specify data type to evaluate
    metrics = ['mmd', 'jsd', 'frid', 'fsvd', 'fpvd']  # specify metrics to evaluate

    # 📌 Set paths - using the same paths as the original script
    reference_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/dataset/range08"  # Ground truth data
    samples_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/code/LiDAR-Diffusion/08-dir-099epoch-scratch-theta-alltokens_09_July_2025/pointclouds"  # Generated data

    # Output directory for CSV files
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_results")
    os.makedirs(output_dir, exist_ok=True)

    # 📌 Read samples files
    samples_files = sorted([f for f in os.listdir(samples_folder) if f.endswith(".txt")])

    # 📌 Load reference and samples data (only files that exist in samples)
    reference_pcds = []
    samples_pcds = []

    for samp_file in samples_files:
        idx = samples_files.index(samp_file) + 1
        print(f"🔍 Processing file: {samp_file} ({idx}/{len(samples_files)})")
        ref_path = os.path.join(reference_folder, samp_file)
        samp_path = os.path.join(samples_folder, samp_file)

        if not os.path.exists(ref_path):
            print(f"⚠️ Warning: {samp_file} does not exist in reference, skipping...")
            continue

        # ✅ Load .txt point cloud data
        ref_pcd = np.loadtxt(ref_path)  # Shape (N, 3)
        samp_pcd = np.loadtxt(samp_path)
        samp_pcd = samp_pcd[:, :3]  # Shape becomes (M, 3)

        reference_pcds.append(ref_pcd)
        samples_pcds.append(samp_pcd)

    # 🚀 Compute metrics and get results
    print(f"🎯 Computing metrics for {len(samples_pcds)} point cloud pairs...")
    results = evaluate_with_results(reference_pcds, samples_pcds, metrics, data)

    # Add metadata
    checkpoint_name = os.path.basename(os.path.dirname(samples_folder))
    results['checkpoint'] = checkpoint_name
    results['num_samples'] = len(samples_pcds)

    # Save results to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create DataFrame with single row
    df = pd.DataFrame([results])

    # Reorder columns to put checkpoint info first
    cols = ['checkpoint', 'num_samples'] + [col for col in df.columns if col not in ['checkpoint', 'num_samples']]
    df = df[cols]

    # Save results
    csv_path = os.path.join(output_dir, f"single_checkpoint_evaluation_{checkpoint_name}_{timestamp}.csv")
    df.to_csv(csv_path, index=False, float_format='%.6f')

    print(f"\n💾 Results saved to: {csv_path}")
    print(f"\n📊 RESULTS:")
    print(f"Checkpoint: {checkpoint_name}")
    print(f"Number of samples: {len(samples_pcds)}")
    for metric in metrics:
        if metric in results:
            print(f"{metric.upper():>6}: {results[metric]:.6f}")

    print("✅ Evaluation completed!")

if __name__ == "__main__":
    main()
