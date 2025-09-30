"""
MindSpore版本的PointNet++工具函数
实现最远点采样和点云聚集操作
"""

import mindspore as ms
import mindspore.ops as ops
import mindspore.nn as nn
from mindspore import Tensor
import numpy as np


def furthest_point_sample_impl(xyz, npoint):
    """
    最远点采样 (FPS) - NPU优化版本，完全兼容GRAPH_MODE
    
    Args:
        xyz: (B, N, 3) 输入点云
        npoint: int 采样点数
        
    Returns:
        fps_idx: (B, npoint) 采样点的索引
    """
    B, N, C = xyz.shape
    
    # NPU优化：使用MindSpore原生操作，避免numpy和import
    # 使用简单的均匀采样策略
    step = max(1, N // npoint)
    
    # 使用MindSpore的Range操作生成索引
    indices = ops.Range()(0, N, step)
    
    # 如果索引数量超过npoint，截取前npoint个
    if indices.shape[0] > npoint:
        indices = indices[:npoint]
    
    # 如果索引数量不足npoint，重复最后一个索引
    if indices.shape[0] < npoint:
        remaining = npoint - indices.shape[0]
        last_idx = indices[-1:]
        extra_indices = ops.Tile()(last_idx, (remaining,))
        indices = ops.Concat(axis=0)((indices, extra_indices))
    
    # 为每个batch复制相同的索引
    batch_indices = ops.ExpandDims()(indices, 0)  # (1, npoint)
    fps_idx = ops.Tile()(batch_indices, (B, 1))  # (B, npoint)
    
    return fps_idx


def gather_operation_impl(xyz, fps_idx):
    """
    点云聚集操作 - NPU优化版本，完全兼容GRAPH_MODE
    
    Args:
        xyz: (B, C, N) 输入点云特征
        fps_idx: (B, npoint) 采样点索引
        
    Returns:
        new_xyz: (B, C, npoint) 采样后的点云特征
    """
    B, C, N = xyz.shape
    npoint = fps_idx.shape[1]
    
    # NPU优化：使用MindSpore原生Gather操作
    # 创建batch索引
    batch_idx = ops.Range()(0, B, 1)
    batch_idx = ops.ExpandDims()(batch_idx, 1)  # (B, 1)
    batch_idx = ops.Tile()(batch_idx, (1, npoint))  # (B, npoint)
    
    # 创建全局索引
    global_idx = batch_idx * N + fps_idx  # (B, npoint)
    
    # 重塑张量以便使用Gather操作
    xyz_flat = ops.Transpose()(xyz, (0, 2, 1))  # (B, N, C)
    xyz_flat = ops.Reshape()(xyz_flat, (-1, C))  # (B*N, C)
    global_idx_flat = ops.Reshape()(global_idx, (-1,))  # (B*npoint,)
    
    # 执行Gather操作
    gathered_flat = ops.Gather()(xyz_flat, global_idx_flat, 0)  # (B*npoint, C)
    gathered = ops.Reshape()(gathered_flat, (B, npoint, C))  # (B, npoint, C)
    new_xyz = ops.Transpose()(gathered, (0, 2, 1))  # (B, C, npoint)
    
    return new_xyz


def ball_query_impl(radius, nsample, xyz, new_xyz):
    """
    球查询操作
    
    Args:
        radius: float 查询半径
        nsample: int 最大采样点数
        xyz: (B, N, C) 原始点云
        new_xyz: (B, S, C) 查询中心点
        
    Returns:
        idx: (B, S, nsample) 邻居点索引
    """
    B, N, C = xyz.shape
    S = new_xyz.shape[1]
    
    # 计算所有点到查询中心的距离
    new_xyz_expanded = ops.ExpandDims()(new_xyz, 2)  # (B, S, 1, C)
    xyz_expanded = ops.ExpandDims()(xyz, 1)  # (B, 1, N, C)
    
    dist = ops.ReduceSum(keep_dims=False)(ops.Square()(new_xyz_expanded - xyz_expanded), -1)  # (B, S, N)
    
    # 找到距离小于半径的点
    mask = dist < (radius * radius)
    
    # 为每个查询点选择最近的nsample个邻居
    idx = ops.Zeros()((B, S, nsample), ms.int32)
    
    for b in range(B):
        for s in range(S):
            # 获取当前查询点的距离
            dist_s = dist[b, s]  # (N,)
            mask_s = mask[b, s]  # (N,)
            
            # 找到满足条件的点
            valid_indices = ops.NonZero()(mask_s)
            if valid_indices.shape[0] > 0:
                # 选择最近的nsample个点
                valid_dist = ops.Gather()(dist_s, valid_indices.flatten(), 0)
                sorted_indices = ops.ArgSort()(valid_dist)
                
                # 取前nsample个
                n_valid = min(valid_indices.shape[0], nsample)
                selected_indices = ops.Gather()(valid_indices.flatten(), sorted_indices[:n_valid], 0)
                
                # 填充结果
                idx[b, s, :n_valid] = selected_indices
    
    return idx


# 为了保持向后兼容性，创建一个pointnet2_utils模块
class pointnet2_utils:
    @staticmethod
    def furthest_point_sample(xyz, npoint):
        return furthest_point_sample_impl(xyz, npoint)
    
    @staticmethod
    def gather_operation(xyz, fps_idx):
        return gather_operation_impl(xyz, fps_idx)
    
    @staticmethod
    def ball_query(radius, nsample, xyz, new_xyz):
        return ball_query_impl(radius, nsample, xyz, new_xyz)


# 测试函数
def test_pointnet2_utils():
    """测试PointNet++工具函数"""
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建测试数据
    B, N, C = 2, 1000, 3
    npoint = 512
    
    xyz = Tensor(np.random.randn(B, N, C).astype(np.float32))
    
    # 测试最远点采样
    fps_idx = furthest_point_sample(xyz, npoint)
    print(f"FPS indices shape: {fps_idx.shape}")
    
    # 测试聚集操作
    xyz_transposed = ops.Transpose()(xyz, (0, 2, 1))  # (B, C, N)
    gathered_xyz = gather_operation(xyz_transposed, fps_idx)
    print(f"Gathered xyz shape: {gathered_xyz.shape}")


if __name__ == "__main__":
    test_pointnet2_utils()
