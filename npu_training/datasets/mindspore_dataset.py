"""
MindSpore版本的数据集类
适配MindSpore的Dataset接口
"""

import mindspore as ms
import mindspore.dataset as ds
import numpy as np
import os
import h5py
from mindspore import Tensor
import mindspore.ops as ops


class PointCloudDataset(ms.dataset.Dataset):
    """MindSpore点云数据集基类"""
    
    def __init__(self, data_path, split='train', num_points=1024, transform=None):
        super().__init__()
        self.data_path = data_path
        self.split = split
        self.num_points = num_points
        self.transform = transform
        self.data = []
        self.labels = []
        self._load_data()
    
    def _load_data(self):
        """加载数据，子类需要实现"""
        raise NotImplementedError
    
    def __getitem__(self, index):
        """获取单个样本"""
        points = self.data[index]
        label = self.labels[index]
        
        # 数据预处理
        if self.transform:
            points = self.transform(points)
        
        # 确保点云数量一致
        if len(points) > self.num_points:
            # 随机采样
            indices = np.random.choice(len(points), self.num_points, replace=False)
            points = points[indices]
        elif len(points) < self.num_points:
            # 重复采样
            indices = np.random.choice(len(points), self.num_points, replace=True)
            points = points[indices]
        
        return points.astype(np.float32), label.astype(np.int32)
    
    def __len__(self):
        return len(self.data)


class ModelNetDataset(PointCloudDataset):
    """ModelNet数据集 - MindSpore版本"""
    
    def __init__(self, data_path, split='train', num_points=1024, transform=None, use_normals=True):
        self.use_normals = use_normals
        super().__init__(data_path, split, num_points, transform)
    
    def _load_data(self):
        """加载ModelNet数据"""
        if self.split == 'train':
            file_path = os.path.join(self.data_path, 'ply_data_train.h5')
        else:
            file_path = os.path.join(self.data_path, 'ply_data_test.h5')
        
        with h5py.File(file_path, 'r') as f:
            points = f['data'][:]
            labels = f['label'][:]
        
        # 处理点云数据
        for i in range(len(points)):
            point_cloud = points[i]
            if not self.use_normals:
                point_cloud = point_cloud[:, :3]  # 只保留坐标
            
            self.data.append(point_cloud)
            self.labels.append(labels[i])


class ScanObjectNNDataset(PointCloudDataset):
    """ScanObjectNN数据集 - MindSpore版本"""
    
    def __init__(self, data_path, split='train', num_points=1024, transform=None, variant='obj_only'):
        self.variant = variant  # obj_only, obj_bg, pb_t50_rs
        super().__init__(data_path, split, num_points, transform)
    
    def _load_data(self):
        """加载ScanObjectNN数据"""
        file_path = os.path.join(self.data_path, f'{self.variant}_{self.split}.h5')
        
        with h5py.File(file_path, 'r') as f:
            points = f['data'][:]
            labels = f['label'][:]
        
        for i in range(len(points)):
            self.data.append(points[i])
            self.labels.append(labels[i])


class ShapeNetDataset(PointCloudDataset):
    """ShapeNet数据集 - MindSpore版本"""
    
    def __init__(self, data_path, split='train', num_points=1024, transform=None, categories=None):
        self.categories = categories
        super().__init__(data_path, split, num_points, transform)
    
    def _load_data(self):
        """加载ShapeNet数据"""
        for category in self.categories:
            category_path = os.path.join(self.data_path, category, self.split)
            if not os.path.exists(category_path):
                continue
            
            for file_name in os.listdir(category_path):
                if file_name.endswith('.npy'):
                    file_path = os.path.join(category_path, file_name)
                    points = np.load(file_path)
                    
                    self.data.append(points)
                    self.labels.append(self.categories.index(category))


class PointCloudTransform:
    """点云数据变换类"""
    
    def __init__(self, rotate=True, scale=True, translate=True, jitter=True):
        self.rotate = rotate
        self.scale = scale
        self.translate = translate
        self.jitter = jitter
    
    def __call__(self, points):
        """应用变换"""
        if self.rotate:
            points = self._rotate_points(points)
        
        if self.scale:
            points = self._scale_points(points)
        
        if self.translate:
            points = self._translate_points(points)
        
        if self.jitter:
            points = self._jitter_points(points)
        
        return points
    
    def _rotate_points(self, points):
        """随机旋转点云"""
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        rotation_matrix = np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ])
        
        return points @ rotation_matrix.T
    
    def _scale_points(self, points):
        """随机缩放点云"""
        scale = np.random.uniform(0.8, 1.2)
        return points * scale
    
    def _translate_points(self, points):
        """随机平移点云"""
        translation = np.random.uniform(-0.1, 0.1, 3)
        return points + translation
    
    def _jitter_points(self, points):
        """添加噪声"""
        noise = np.random.normal(0, 0.01, points.shape)
        return points + noise


def create_mindspore_dataloader(dataset, batch_size=32, shuffle=True, num_workers=4):
    """
    创建MindSpore数据加载器
    
    Args:
        dataset: 数据集实例
        batch_size: 批次大小
        shuffle: 是否打乱数据
        num_workers: 工作进程数
        
    Returns:
        dataloader: MindSpore数据加载器
    """
    # 创建GeneratorDataset
    dataloader = ds.GeneratorDataset(
        dataset,
        column_names=["points", "labels"],
        shuffle=shuffle,
        num_parallel_workers=num_workers
    )
    
    # 设置批次大小
    dataloader = dataloader.batch(batch_size, drop_remainder=True)
    
    return dataloader


# 测试函数
def test_dataset():
    """测试数据集功能"""
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建模拟数据
    num_samples = 100
    num_points = 1024
    
    # 模拟点云数据
    points_data = []
    labels_data = []
    
    for i in range(num_samples):
        # 生成随机点云
        points = np.random.randn(num_points, 3)
        label = np.random.randint(0, 10)
        
        points_data.append(points)
        labels_data.append(label)
    
    # 创建自定义数据集
    class MockDataset(PointCloudDataset):
        def _load_data(self):
            self.data = points_data
            self.labels = labels_data
    
    # 创建数据集实例
    transform = PointCloudTransform()
    dataset = MockDataset("", "train", num_points=1024, transform=transform)
    
    # 创建数据加载器
    dataloader = create_mindspore_dataloader(dataset, batch_size=4, shuffle=True)
    
    # 测试数据加载
    for i, (points, labels) in enumerate(dataloader):
        print(f"Batch {i}: points shape = {points.shape}, labels shape = {labels.shape}")
        if i >= 2:  # 只测试前3个批次
            break


if __name__ == "__main__":
    test_dataset()
