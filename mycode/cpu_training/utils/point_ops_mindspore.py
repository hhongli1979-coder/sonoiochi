"""
MindSpore版本的点云操作函数
实现FPS (Farthest Point Sampling) 和 KNN (K-Nearest Neighbors)
"""

import mindspore as ms
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common.initializer import Normal
import numpy as np


def fps_mindspore(xyz, npoint):
    """
    Farthest Point Sampling (FPS) - MindSpore版本
    
    Args:
        xyz: (B, N, 3) 输入点云
        npoint: 采样点数量
        
    Returns:
        new_xyz: (B, npoint, 3) 采样后的点云
        fps_idx: (B, npoint) 采样点的索引
    """
    B, N, C = xyz.shape
    
    # 初始化输出
    new_xyz = ops.Zeros()((B, npoint, C), ms.float32)
    fps_idx = ops.Zeros()((B, npoint), ms.int32)
    
    # 操作
    square = ops.Square()
    reduce_sum = ops.ReduceSum(keep_dims=False)
    reduce_max = ops.ReduceMax(keep_dims=False)
    argmax = ops.ArgMax(axis=1)
    expand_dims = ops.ExpandDims()
    gather = ops.Gather()
    
    for b in range(B):
        # 随机选择第一个点
        first_idx = ops.UniformInt()(Tensor(0, ms.int32), Tensor(N, ms.int32), (1,))
        fps_idx[b, 0] = first_idx[0]
        new_xyz[b, 0] = xyz[b, first_idx[0]]
        
        # 计算距离矩阵
        for i in range(1, npoint):
            # 计算当前采样点到所有点的距离
            current_points = new_xyz[b, :i]  # (i, 3)
            current_points_expanded = expand_dims(current_points, 1)  # (i, 1, 3)
            all_points = xyz[b]  # (N, 3)
            all_points_expanded = expand_dims(all_points, 0)  # (1, N, 3)
            
            # 计算距离
            dist = square(current_points_expanded - all_points_expanded)  # (i, N, 3)
            dist = reduce_sum(dist, -1)  # (i, N)
            
            # 找到每个点到已采样点的最小距离
            min_dist = reduce_max(dist, 0)  # (N,)
            
            # 选择距离最大的点
            farthest_idx = argmax(min_dist)
            fps_idx[b, i] = farthest_idx
            new_xyz[b, i] = xyz[b, farthest_idx]
    
    return new_xyz, fps_idx


def knn_point_mindspore(k, xyz1, xyz2):
    """
    K-Nearest Neighbors (KNN) - MindSpore版本
    
    Args:
        k: 邻居数量
        xyz1: (B, N, 3) 查询点云
        xyz2: (B, M, 3) 参考点云
        
    Returns:
        idx: (B, N, k) 最近邻索引
        dist: (B, N, k) 最近邻距离
    """
    B, N, C = xyz1.shape
    _, M, _ = xyz2.shape
    
    # 计算距离矩阵
    xyz1_expanded = ops.ExpandDims()(xyz1, 2)  # (B, N, 1, 3)
    xyz2_expanded = ops.ExpandDims()(xyz2, 1)  # (B, 1, M, 3)
    
    # 计算欧几里得距离
    square = ops.Square()
    reduce_sum = ops.ReduceSum(keep_dims=False)
    sqrt = ops.Sqrt()
    
    dist_matrix = square(xyz1_expanded - xyz2_expanded)  # (B, N, M, 3)
    dist_matrix = reduce_sum(dist_matrix, -1)  # (B, N, M)
    dist_matrix = sqrt(dist_matrix)  # (B, N, M)
    
    # 找到k个最近邻
    topk = ops.TopK(sorted=True)
    dist, idx = topk(dist_matrix, k)
    
    return idx, dist


def ball_query_mindspore(radius, nsample, xyz, new_xyz):
    """
    Ball Query - MindSpore版本
    
    Args:
        radius: 查询半径
        nsample: 最大采样数量
        xyz: (B, N, 3) 原始点云
        new_xyz: (B, S, 3) 查询点云
        
    Returns:
        idx: (B, S, nsample) 邻居索引
    """
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    
    # 计算距离矩阵
    new_xyz_expanded = ops.ExpandDims()(new_xyz, 2)  # (B, S, 1, 3)
    xyz_expanded = ops.ExpandDims()(xyz, 1)  # (B, 1, N, 3)
    
    square = ops.Square()
    reduce_sum = ops.ReduceSum(keep_dims=False)
    sqrt = ops.Sqrt()
    
    dist_matrix = square(new_xyz_expanded - xyz_expanded)  # (B, S, N, 3)
    dist_matrix = reduce_sum(dist_matrix, -1)  # (B, S, N)
    dist_matrix = sqrt(dist_matrix)  # (B, S, N)
    
    # 创建半径掩码
    radius_mask = dist_matrix < radius  # (B, S, N)
    
    # 初始化输出
    idx = ops.Zeros()((B, S, nsample), ms.int32)
    
    for b in range(B):
        for s in range(S):
            # 找到在半径内的点
            valid_mask = radius_mask[b, s]  # (N,)
            valid_indices = ops.NonZero()(valid_mask)[0]  # 获取有效索引
            
            if valid_indices.shape[0] > 0:
                # 如果有效点数量超过nsample，随机选择
                if valid_indices.shape[0] > nsample:
                    # 随机选择nsample个点
                    perm = ops.Randperm(max_length=valid_indices.shape[0])(Tensor(valid_indices.shape[0], ms.int32))
                    selected_indices = ops.Gather()(valid_indices, perm, 0)[:nsample]
                else:
                    # 如果有效点数量不足，用第一个点填充
                    selected_indices = valid_indices
                    if selected_indices.shape[0] < nsample:
                        padding = ops.Zeros()((nsample - selected_indices.shape[0],), ms.int32)
                        selected_indices = ops.Concat(axis=0)([selected_indices, padding])
                
                idx[b, s] = selected_indices
            else:
                # 如果没有有效点，用0填充
                idx[b, s] = ops.Zeros()((nsample,), ms.int32)
    
    return idx


# 测试函数
def test_point_ops():
    """测试点云操作函数"""
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建测试数据
    B, N, M = 2, 1000, 500
    xyz1 = Tensor(shape=(B, N, 3), dtype=ms.float32, init=Normal())
    xyz2 = Tensor(shape=(B, M, 3), dtype=ms.float32, init=Normal())
    
    # 测试FPS
    npoint = 100
    new_xyz, fps_idx = fps_mindspore(xyz1, npoint)
    print(f"FPS output shape: {new_xyz.shape}")
    print(f"FPS indices shape: {fps_idx.shape}")
    
    # 测试KNN
    k = 8
    knn_idx, knn_dist = knn_point_mindspore(k, xyz1, xyz2)
    print(f"KNN indices shape: {knn_idx.shape}")
    print(f"KNN distances shape: {knn_dist.shape}")
    
    # 测试Ball Query
    radius = 0.1
    nsample = 16
    ball_idx = ball_query_mindspore(radius, nsample, xyz1, xyz2)
    print(f"Ball Query indices shape: {ball_idx.shape}")


if __name__ == "__main__":
    test_point_ops()
