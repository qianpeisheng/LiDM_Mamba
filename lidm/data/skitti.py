import os
import glob
import numpy as np
from lidm.data.kitti import SemanticKITTIBase

class SemanticKITTITextBase(SemanticKITTIBase):
    def __init__(self, text_root, split='train', dataset_config=None, aug_config=None, condition_key="text", **kwargs):
        super().__init__(
            # data_root='/data1/lishijie/stu/shiqi/dataset',
            data_root='/nas/shijie/canele6/lishijie/stu/shiqi/dataset',
            split=split,
            dataset_config=dataset_config,
            aug_config=aug_config,
            condition_key=condition_key,
            **kwargs
        )
        self.text_root = text_root
        self.data = self._load_text_data()

        if len(self.data) == 0:
            raise ValueError(f"❌ No data found! Check your text and LiDAR dataset paths.")

    def _load_text_data(self):
        """ 读取文本数据，获取对应的点云路径 """
        split_seqs = {
        "train": ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10'],
        "val":   ['08'],
        "test":  ['11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21']
        }

        assert self.split in split_seqs, f"❌ Unknown split: {self.split}"
        selected_seqs = split_seqs[self.split]

        valid_data = []

        for seq_id in selected_seqs:
            text_files = sorted(glob.glob(os.path.join(self.text_root, f"sequences/{seq_id}/*.txt")))
            for text_file in text_files:
                file_name = text_file.split("/")[-1].replace(".txt", ".bin")
                lidar_path = os.path.join(self.data_root, f"sequences/{seq_id}/velodyne/{file_name}")

                if os.path.exists(lidar_path):
                    valid_data.append((lidar_path, text_file))
                else:
                    print(f"⚠️ 点云文件 {lidar_path} 不存在，跳过该文本！")

        print(f"✅ Loaded {len(valid_data)} samples for split='{self.split}' ({selected_seqs})")
        return valid_data

    def __getitem__(self, idx):
        example = dict()
        lidar_path, text_path = self.data[idx]

        # 加载点云数据
        sweep = self.load_lidar_sweep(lidar_path)
        proj_range, sem_map = self.load_semantic_map(lidar_path, sweep)
        proj_range, proj_mask = self.process_scan(proj_range)

        # 处理语义分割信息
        example["image"], example["mask"] = proj_range, proj_mask
        example["segmentation"] = sem_map

        # 读取文本数据
        with open(text_path, 'r') as f:
            text = f.read().strip()
        example["text"] = text  # 直接存储字符串

        return example

class SemanticKITTITrain(SemanticKITTITextBase):
    def __init__(self, dataset_config, aug_config, **kwargs):
        super().__init__(
            # text_root='/data1/lishijie/stu/shiqi/Descriptions',
            text_root='/nas/shijie/canele6/lishijie/stu/shiqi/Descriptions',
            split='train',
            dataset_config=dataset_config,
            aug_config=aug_config,
            **kwargs
        )

class SemanticKITTIValidation(SemanticKITTITextBase):
    def __init__(self, dataset_config, aug_config, **kwargs):
        super().__init__(
            # text_root='/data1/lishijie/stu/shiqi/Descriptions',
            text_root='/nas/shijie/canele6/lishijie/stu/shiqi/Descriptions',
            split='val',
            dataset_config=dataset_config,
            aug_config=aug_config,
            **kwargs
        )