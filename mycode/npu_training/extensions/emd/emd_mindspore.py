"""
MindSpore版本的Earth Mover Distance (EMD)损失函数
实现点云重建的EMD损失
"""

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np


class EarthMoverDistance(nn.Cell):
    """Earth Mover Distance (EMD)损失函数 - MindSpore版本"""
    
    def __init__(self):
        super().__init__()
        self.reduce_mean = ops.ReduceMean(keep_dims=False)
        self.reduce_sum = ops.ReduceSum(keep_dims=False)
        self.expand_dims = ops.ExpandDims()
        self.square = ops.Square()
        self.sqrt = ops.Sqrt()
        
    def construct(self, xyz1, xyz2):
        """
        计算Earth Mover Distance损失
        
        Args:
            xyz1: (B, N, 3) 第一个点云
            xyz2: (B, M, 3) 第二个点云
            
        Returns:
            loss: 标量损失值
        """
        B, N, _ = xyz1.shape
        _, M, _ = xyz2.shape
        
        # 简化的EMD实现：使用Hausdorff距离作为近似
        # 计算从xyz1到xyz2的最小距离
        xyz1_expanded = self.expand_dims(xyz1, 2)  # (B, N, 1, 3)
        xyz2_expanded = self.expand_dims(xyz2, 1)  # (B, 1, M, 3)
        
        # 计算欧几里得距离矩阵
        dist_matrix = self.square(xyz1_expanded - xyz2_expanded)  # (B, N, M, 3)
        dist_matrix = self.reduce_sum(dist_matrix, -1)  # (B, N, M)
        dist_matrix = self.sqrt(dist_matrix)  # (B, N, M)
        
        # 从xyz1到xyz2的最小距离
        min_dist_1_to_2 = ops.ReduceMin(keep_dims=False)(dist_matrix, 2)  # (B, N)
        hausdorff_1_to_2 = ops.ReduceMax(keep_dims=False)(min_dist_1_to_2, 1)  # (B,)
        
        # 从xyz2到xyz1的最小距离
        min_dist_2_to_1 = ops.ReduceMin(keep_dims=False)(dist_matrix, 1)  # (B, M)
        hausdorff_2_to_1 = ops.ReduceMax(keep_dims=False)(min_dist_2_to_1, 1)  # (B,)
        
        # Hausdorff距离
        hausdorff_dist = hausdorff_1_to_2 + hausdorff_2_to_1
        
        # 简化的EMD：使用平均距离作为近似
        avg_dist_1_to_2 = self.reduce_mean(min_dist_1_to_2, 1)  # (B,)
        avg_dist_2_to_1 = self.reduce_mean(min_dist_2_to_1, 1)  # (B,)
        
        # EMD损失
        emd_loss = self.reduce_mean(avg_dist_1_to_2 + avg_dist_2_to_1, 0)
        
        return emd_loss


# 为了保持向后兼容性
earth_mover_distance = EarthMoverDistance


# 测试函数
def test_emd():
    """测试EMD损失函数"""
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建测试数据
    B, N, M = 2, 100, 100
    xyz1 = Tensor(np.random.randn(B, N, 3).astype(np.float32))
    xyz2 = Tensor(np.random.randn(B, M, 3).astype(np.float32))
    
    # 测试EMD损失
    emd_loss = EarthMoverDistance()
    loss = emd_loss(xyz1, xyz2)
    print(f"EMD Loss: {loss}")


if __name__ == "__main__":
    test_emd()
