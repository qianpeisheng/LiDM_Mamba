import os
import sys
import numpy as np

# Add the project path to import lidm modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from lidm.eval.eval_utils import evaluate

data = '64'  # specify data type to evaluate
metrics = ['mmd', 'jsd', 'frid', 'fsvd', 'fpvd']  # specify metrics to evaluate

# 📌 设定路径
reference_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/dataset/range08"  # 📂 真实点云数据 (Ground Truth)
# samples_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/result/lidar_diffusion/08-dir-199epoch-scratch-theta-alltokens"  # 📂 生成点云数据 (LiDAR diffusion 生成)
# samples_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/result/lidar_diffusion/08-dir-199epoch-scratch-gamma-onetoken"  # 📂 生成点云数据 (LiDAR diffusion 生成)
samples_folder = "/nas/shijie/canele6/lishijie/stu/shiqi/result/lidar_diffusion/08-dir-249epoch-scratch-theta-alltokens"  # 📂 生成点云数据 (LiDAR diffusion 生成)

# 📌 读取 `samples` (仅计算 `samples` 中的点云)
samples_files = sorted([f for f in os.listdir(samples_folder) if f.endswith(".txt")])

# 📌 读取 `reference` (只加载 `samples` 里存在的文件)
reference_pcds = []
samples_pcds = []

for samp_file in samples_files:
    idx = samples_files.index(samp_file) + 1
    print(f"🔍 处理文件: {samp_file} ({idx}/{len(samples_files)})")
    ref_path = os.path.join(reference_folder, samp_file)  # `samples` 也在 `reference`
    samp_path = os.path.join(samples_folder, samp_file)

    if not os.path.exists(ref_path):
        print(f"⚠️ Warning: {samp_file} 不存在于 `reference`，跳过...")
        continue  # 忽略 `reference` 里没有的文件

    # ✅ 加载 `.txt` 点云数据
    ref_pcd = np.loadtxt(ref_path)  # 形状 (N, 3)
    samp_pcd = np.loadtxt(samp_path)
    samp_pcd = samp_pcd[:, :3]  # 形状变为 (M, 3)

    reference_pcds.append(ref_pcd)
    samples_pcds.append(samp_pcd)

# 🚀 计算指标
print(f"🎯 计算 {len(samples_pcds)} 组点云指标...")
evaluate(reference_pcds, samples_pcds, metrics, data)
print("✅ 计算完成！")