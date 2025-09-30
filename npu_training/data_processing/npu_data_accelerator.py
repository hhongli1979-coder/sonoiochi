import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
from utils.logger import *

class NPUDataAccelerator:
    """
    NPU数据预处理加速器 - 在NPU上加速数据预处理
    """
    def __init__(self, device_id=0):
        self.device_id = device_id
        self.setup_npu_context()
        
    def setup_npu_context(self):
        """设置NPU上下文用于数据预处理"""
        try:
            ms.context.set_context(
                device_target='Ascend',
                device_id=self.device_id,
                mode=ms.context.PYNATIVE_MODE
            )
            print_log(f'[NPUDataAccelerator] NPU数据预处理加速器已启用', logger='ReCon')
        except Exception as e:
            print_log(f'[NPUDataAccelerator] NPU设置失败: {e}', logger='ReCon')
    
    def accelerate_point_cloud_processing(self, points):
        """
        在NPU上加速点云预处理
        """
        try:
            # 点云归一化 - 在NPU上运行
            points_np = points.asnumpy() if hasattr(points, 'asnumpy') else points
            points_tensor = ms.Tensor(points_np, ms.float32)
            
            # 在NPU上执行点云预处理
            # 1. 点云归一化
            mean = ops.mean(points_tensor, axis=1, keep_dims=True)
            std = ops.std(points_tensor, axis=1, keep_dims=True)
            normalized_points = (points_tensor - mean) / (std + 1e-8)
            
            # 2. 点云增强
            # 随机旋转
            rotation_matrix = self._generate_rotation_matrix(points_tensor.shape[0])
            rotated_points = ops.matmul(normalized_points, rotation_matrix)
            
            return rotated_points
            
        except Exception as e:
            print_log(f'[NPUDataAccelerator] 点云预处理失败: {e}', logger='ReCon')
            return points
    
    def accelerate_image_processing(self, images):
        """
        在NPU上加速图像预处理
        """
        try:
            # 图像预处理 - 在NPU上运行
            images_np = images.asnumpy() if hasattr(images, 'asnumpy') else images
            images_tensor = ms.Tensor(images_np, ms.float32)
            
            # 在NPU上执行图像预处理
            # 1. 图像归一化
            mean = ms.Tensor([0.485, 0.456, 0.406], ms.float32).reshape(1, 3, 1, 1)
            std = ms.Tensor([0.229, 0.224, 0.225], ms.float32).reshape(1, 3, 1, 1)
            normalized_images = (images_tensor - mean) / std
            
            # 2. 图像增强
            # 随机裁剪
            cropped_images = self._random_crop(normalized_images)
            
            return cropped_images
            
        except Exception as e:
            print_log(f'[NPUDataAccelerator] 图像预处理失败: {e}', logger='ReCon')
            return images
    
    def _generate_rotation_matrix(self, batch_size):
        """生成随机旋转矩阵"""
        # 生成随机旋转角度
        angles = np.random.uniform(-0.1, 0.1, (batch_size, 3))
        
        # 构建旋转矩阵
        rotation_matrices = []
        for i in range(batch_size):
            # 简化的旋转矩阵
            cos_a, sin_a = np.cos(angles[i, 0]), np.sin(angles[i, 0])
            cos_b, sin_b = np.cos(angles[i, 1]), np.sin(angles[i, 1])
            cos_c, sin_c = np.cos(angles[i, 2]), np.sin(angles[i, 2])
            
            # 3D旋转矩阵
            R = np.array([
                [cos_a*cos_b, cos_a*sin_b*sin_c - sin_a*cos_c, cos_a*sin_b*cos_c + sin_a*sin_c],
                [sin_a*cos_b, sin_a*sin_b*sin_c + cos_a*cos_c, sin_a*sin_b*cos_c - cos_a*sin_c],
                [-sin_b, cos_b*sin_c, cos_b*cos_c]
            ])
            rotation_matrices.append(R)
        
        return ms.Tensor(np.array(rotation_matrices), ms.float32)
    
    def _random_crop(self, images, crop_size=224):
        """随机裁剪图像"""
        B, C, H, W = images.shape
        if H == crop_size and W == crop_size:
            return images
        
        # 随机裁剪
        start_h = np.random.randint(0, H - crop_size + 1)
        start_w = np.random.randint(0, W - crop_size + 1)
        
        cropped = images[:, :, start_h:start_h+crop_size, start_w:start_w+crop_size]
        return cropped

