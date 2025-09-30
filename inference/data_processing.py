"""
数据处理模块 - 处理3D点云和图像数据
"""
import torch
import numpy as np
from PIL import Image
from typing import Union, Tuple, Optional
from config import Config

# 可选依赖
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("警告: opencv-python 未安装，图像处理功能受限")

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    print("警告: open3d 未安装，点云处理功能受限")

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False
    print("警告: trimesh 未安装，3D处理功能受限")

class PointCloudProcessor:
    """3D点云处理器"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        
    def load_point_cloud(self, file_path: str) -> np.ndarray:
        """
        加载点云文件
        
        Args:
            file_path: 点云文件路径 (支持 .ply, .pcd, .xyz, .txt)
            
        Returns:
            points: [N, 3] 点云坐标
        """
        if file_path.endswith('.ply') and HAS_OPEN3D:
            pcd = o3d.io.read_point_cloud(file_path)
            points = np.asarray(pcd.points)
        elif file_path.endswith('.pcd') and HAS_OPEN3D:
            pcd = o3d.io.read_point_cloud(file_path)
            points = np.asarray(pcd.points)
        elif file_path.endswith(('.xyz', '.txt')):
            points = np.loadtxt(file_path)
        else:
            if not HAS_OPEN3D and file_path.endswith(('.ply', '.pcd')):
                raise ImportError("需要安装 open3d 来处理 .ply 和 .pcd 文件")
            raise ValueError(f"不支持的文件格式: {file_path}")
            
        return points
    
    def normalize_point_cloud(self, points: np.ndarray) -> np.ndarray:
        """
        标准化点云
        
        Args:
            points: [N, 3] 点云坐标
            
        Returns:
            normalized_points: [N, 3] 标准化后的点云
        """
        # 中心化
        centroid = np.mean(points, axis=0)
        centered_points = points - centroid
        
        # 缩放
        max_dist = np.max(np.linalg.norm(centered_points, axis=1))
        if max_dist > 0:
            normalized_points = centered_points / max_dist
        else:
            normalized_points = centered_points
            
        return normalized_points
    
    def sample_points(self, points: np.ndarray, num_points: int) -> np.ndarray:
        """
        采样点云到指定数量
        
        Args:
            points: [N, 3] 点云坐标
            num_points: 目标点数
            
        Returns:
            sampled_points: [num_points, 3] 采样后的点云
        """
        if len(points) >= num_points:
            # 随机采样
            indices = np.random.choice(len(points), num_points, replace=False)
            return points[indices]
        else:
            # 重复采样
            indices = np.random.choice(len(points), num_points, replace=True)
            return points[indices]
    
    def process_point_cloud(self, file_path: str) -> torch.Tensor:
        """
        完整的点云处理流程
        
        Args:
            file_path: 点云文件路径
            
        Returns:
            processed_points: [1, N, 3] 处理后的点云张量
        """
        # 加载点云
        points = self.load_point_cloud(file_path)
        
        # 标准化
        if self.config.POINT_CLOUD_NORMALIZE:
            points = self.normalize_point_cloud(points)
        
        # 采样
        points = self.sample_points(points, self.config.INPUT_POINT_CLOUD_SIZE)
        
        # 转换为张量
        points_tensor = torch.FloatTensor(points).unsqueeze(0)  # [1, N, 3]
        
        return points_tensor

class ImageProcessor:
    """图像处理器"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        
    def load_image(self, file_path: str) -> np.ndarray:
        """
        加载图像文件
        
        Args:
            file_path: 图像文件路径
            
        Returns:
            image: [H, W, 3] 图像数组
        """
        if HAS_CV2:
            image = cv2.imread(file_path)
            if image is None:
                raise ValueError(f"无法加载图像: {file_path}")
            # BGR转RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # 使用PIL作为fallback
            pil_image = Image.open(file_path)
            image = np.array(pil_image)
            if len(image.shape) == 2:  # 灰度图转RGB
                image = np.stack([image] * 3, axis=-1)
        
        return image
    
    def resize_image(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        调整图像尺寸
        
        Args:
            image: [H, W, 3] 图像数组
            target_size: (width, height) 目标尺寸
            
        Returns:
            resized_image: [target_height, target_width, 3] 调整后的图像
        """
        if HAS_CV2:
            return cv2.resize(image, target_size)
        else:
            # 使用PIL作为fallback
            pil_image = Image.fromarray(image)
            resized_pil = pil_image.resize(target_size)
            return np.array(resized_pil)
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        标准化图像
        
        Args:
            image: [H, W, 3] 图像数组 (0-255)
            
        Returns:
            normalized_image: [H, W, 3] 标准化后的图像 (0-1)
        """
        return image.astype(np.float32) / 255.0
    
    def process_image(self, file_path: str) -> torch.Tensor:
        """
        完整的图像处理流程
        
        Args:
            file_path: 图像文件路径
            
        Returns:
            processed_image: [1, 3, H, W] 处理后的图像张量
        """
        # 加载图像
        image = self.load_image(file_path)
        
        # 调整尺寸
        image = self.resize_image(image, self.config.INPUT_IMAGE_SIZE)
        
        # 标准化
        if self.config.IMAGE_NORMALIZE:
            image = self.normalize_image(image)
        
        # 转换为张量并调整维度
        image_tensor = torch.FloatTensor(image).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        
        return image_tensor

class DataProcessor:
    """统一的数据处理器"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        self.point_processor = PointCloudProcessor(config)
        self.image_processor = ImageProcessor(config)
    
    def process_inputs(self, point_cloud_path: Optional[str] = None, 
                      image_path: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        处理输入数据
        
        Args:
            point_cloud_path: 点云文件路径
            image_path: 图像文件路径
            
        Returns:
            point_cloud_tensor: [1, N, 3] 点云张量
            image_tensor: [1, 3, H, W] 图像张量
        """
        # 处理点云
        if point_cloud_path:
            point_cloud_tensor = self.point_processor.process_point_cloud(point_cloud_path)
        else:
            # 创建默认点云（单位立方体）
            points = np.random.rand(self.config.INPUT_POINT_CLOUD_SIZE, 3) * 2 - 1
            point_cloud_tensor = torch.FloatTensor(points).unsqueeze(0)
        
        # 处理图像
        if image_path:
            image_tensor = self.image_processor.process_image(image_path)
        else:
            # 创建默认图像（随机噪声）
            image = np.random.rand(*self.config.INPUT_IMAGE_SIZE, 3)
            image_tensor = torch.FloatTensor(image).permute(2, 0, 1).unsqueeze(0)
        
        return point_cloud_tensor, image_tensor
