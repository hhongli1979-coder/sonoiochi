import os
import mindspore as ms
import numpy as np
import cv2
import pandas as pd
from mindspore.dataset import GeneratorDataset
from .io import IO
from .build import DATASETS
from utils.logger import *
from utils.transforms import get_transforms


@DATASETS.register_module()
class ShapeNet:
    def __init__(self, config):
        self.data_root = config.DATA_PATH
        self.pc_path = config.PC_PATH
        self.img_path = config.IMG_PATH
        self.ratio = config.ratio
        
        self.text_list = {}
        self.index_list = {}
        for index, row in pd.read_json(config.TEXT_PATH).iterrows():
            self.text_list["0" + str(row['catalogue'])] = row['describe']
            self.index_list["0" + str(row['catalogue'])] = index
        self.subset = config.subset
        self.npoints = config.N_POINTS

        self.data_list_file = os.path.join(self.data_root, f'{self.subset}.txt')
        test_data_list_file = os.path.join(self.data_root, 'test.txt')

        self.sample_points_num = config.npoints
        self.whole = config.get('whole')

        # 图像缩放配置（可选）
        self.img_resize = getattr(config, 'IMG_RESIZE', 256)
        self.img_crop = getattr(config, 'IMG_CROP', 224)
        self.transform = get_transforms(self.img_resize, self.img_crop)['train']

        print_log(f'[DATASET] sample out {self.sample_points_num} points', logger='ShapeNet-55')
        print_log(f'[DATASET] Open file {self.data_list_file}', logger='ShapeNet-55')
        with open(self.data_list_file, 'r') as f:
            lines = f.readlines()
        if self.whole:
            with open(test_data_list_file, 'r') as f:
                test_lines = f.readlines()
            print_log(f'[DATASET] Open file {test_data_list_file}', logger='ShapeNet-55')
            lines = test_lines + lines
        self.file_list = []
        for line in lines[: int(self.ratio * len(lines))]:
            line = line.strip()
            taxonomy_id = line.split('-')[0]
            model_id = line.split('-')[1].split('.')[0]
            self.file_list.append({
                'taxonomy_id': taxonomy_id,
                'model_id': model_id,
                'file_path': line
            })
        print_log(f'[DATASET] load ratio is {self.ratio}', logger='ShapeNet-55')
        print_log(f'[DATASET] {len(self.file_list)} instances were loaded', logger='ShapeNet-55')

        self.permutation = np.arange(self.npoints)
        
        # 预计算一些常用值以提高性能
        self._precompute_values()
    
    def _precompute_values(self):
        """预计算一些值以提高性能"""
        # 预计算文件路径映射
        self.pc_paths = {}
        self.img_paths = {}
        for sample in self.file_list:
            self.pc_paths[sample['file_path']] = os.path.join(self.pc_path, sample['file_path'])
            self.img_paths[sample['file_path']] = os.path.join(self.img_path, sample['file_path'].replace(".npy", ".png"))

    def pc_norm(self, pc):
        """ pc: NxC, return NxC """
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
        pc = pc / m
        return pc

    def random_sample(self, pc, num):
        np.random.shuffle(self.permutation)
        pc = pc[self.permutation[:num]]
        return pc

    def __getitem__(self, idx):
        sample = self.file_list[idx]
        
        # 使用预计算的文件路径
        pc_file_path = self.pc_paths[sample['file_path']]
        img_file_path = self.img_paths[sample['file_path']]
        
        # 加载点云数据
        pc = IO.get(pc_file_path).astype(np.float32)
        
        # 加载图像数据 - 使用稳定的处理方式
        img = cv2.imread(img_file_path)
        if img is None:
            # 如果图像加载失败，创建一个默认图像
            img = np.zeros((self.img_crop, self.img_crop, 3), dtype=np.uint8)
        
        # 稳定的图像预处理：确保输出形状一致
        try:
            # 调整图像大小到指定尺寸
            img = cv2.resize(img, (self.img_crop, self.img_crop))
            # 转换为RGB格式
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # 归一化到[0,1]
            img = img.astype(np.float32) / 255.0
            # 转换为CHW格式 (3, H, W)
            img = img.transpose(2, 0, 1)
            # 确保形状正确
            if img.shape != (3, self.img_crop, self.img_crop):
                # 如果形状不正确，创建默认图像
                img = np.zeros((3, self.img_crop, self.img_crop), dtype=np.float32)
            # 转换为MindSpore Tensor
            img = ms.Tensor(img, ms.float32)
        except Exception as e:
            print(f"Image processing error for {img_file_path}: {e}")
            # 创建默认图像
            img = ms.Tensor(np.zeros((3, self.img_crop, self.img_crop), dtype=np.float32), ms.float32)
        
        # 点云预处理
        pc = self.random_sample(pc, self.sample_points_num)
        pc = self.pc_norm(pc)
        pc = ms.Tensor(pc, ms.float32)
        
        # 文本和标签
        text = self.text_list[sample['taxonomy_id']]
        index = self.index_list[sample['taxonomy_id']]
        label = ms.Tensor(index, ms.int32)
        
        return pc, img, text, label

    def __len__(self):
        return len(self.file_list)
