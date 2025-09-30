# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
# Adapted for MindSpore

import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
from typing import Union


def _validate_chamfer_reduction_inputs(
    batch_reduction: Union[str, None], point_reduction: str
):
    """Check the requested reductions are valid.

    Args:
        batch_reduction: Reduction operation to apply for the loss across the
            batch, can be one of ["mean", "sum"] or None.
        point_reduction: Reduction operation to apply for the loss across the
            points, can be one of ["mean", "sum"].
    """
    if batch_reduction is not None and batch_reduction not in ["mean", "sum"]:
        raise ValueError('batch_reduction must be one of ["mean", "sum"] or None')
    if point_reduction not in ["mean", "sum"]:
        raise ValueError('point_reduction must be one of ["mean", "sum"]')


def _handle_pointcloud_input(
    points: Union[Tensor, None],
    lengths: Union[Tensor, None],
    normals: Union[Tensor, None],
):
    """
    Handle pointcloud input for MindSpore tensors.
    """
    if isinstance(points, Tensor):
        if len(points.shape) != 3:
            raise ValueError("Expected points to be of shape (N, P, D)")
        X = points
        if lengths is not None and (
            len(lengths.shape) != 1 or lengths.shape[0] != X.shape[0]
        ):
            raise ValueError("Expected lengths to be of shape (N,)")
        if lengths is None:
            lengths = Tensor(np.full((X.shape[0],), X.shape[1]), mindspore.int64)
        if normals is not None and len(normals.shape) != 3:
            raise ValueError("Expected normals to be of shape (N, P, 3)")
    else:
        raise ValueError(
            "The input pointclouds should be Tensor of shape "
            "(minibatch, num_points, 3)."
        )
    return X, lengths, normals


def knn_points_mindspore(x, y, lengths1=None, lengths2=None, K=1):
    """
    MindSpore implementation of KNN points.
    """
    # 简化的KNN实现，使用欧几里得距离
    expand_dims = ops.ExpandDims()
    reduce_sum = ops.ReduceSum(keep_dims=True)
    sqrt = ops.Sqrt()
    argmin = ops.Argmin(axis=-1)
    
    # x: (N, P1, D), y: (N, P2, D)
    N, P1, D = x.shape
    P2 = y.shape[1]
    
    # 计算所有点对之间的距离
    # 扩展x和y以便广播计算
    x_expanded = expand_dims(x, 2)  # (N, P1, 1, D)
    y_expanded = expand_dims(y, 1)  # (N, 1, P2, D)
    
    # 计算欧几里得距离
    diff = x_expanded - y_expanded  # (N, P1, P2, D)
    dists_squared = reduce_sum(diff * diff, -1)  # (N, P1, P2)
    dists = sqrt(dists_squared)  # (N, P1, P2)
    
    # 找到最近的点（使用argmin而不是Min）
    min_indices = argmin(dists)  # (N, P1)
    
    # 获取对应的最小距离
    # 创建一个索引张量来获取最小距离
    batch_indices = ops.Range()(Tensor(0, mindspore.int32), Tensor(N, mindspore.int32), Tensor(1, mindspore.int32))
    batch_indices = expand_dims(batch_indices, 1)  # (N, 1)
    batch_indices = ops.BroadcastTo((N, P1))(batch_indices)  # (N, P1)
    
    # 使用gather来获取最小距离
    gather = ops.GatherD()
    min_dists = gather(dists, 2, expand_dims(min_indices, -1))  # (N, P1, 1)
    min_dists = ops.Squeeze(-1)(min_dists)  # (N, P1)
    
    return type('KNNResult', (), {
        'dists': expand_dims(min_dists, -1),  # (N, P1, 1)
        'idx': expand_dims(min_indices, -1)   # (N, P1, 1)
    })()


class ChamferDistance(nn.Cell):
    """MindSpore implementation of Chamfer Distance."""
    
    def __init__(self):
        super(ChamferDistance, self).__init__()
        self.zeros = ops.Zeros()
        self.expand_dims = ops.ExpandDims()
        self.arange = ops.Range()
        self.greater_equal = ops.GreaterEqual()
        self.cast = ops.Cast()
        
    def construct(
        self,
        x,
        y,
        x_lengths=None,
        y_lengths=None,
        x_normals=None,
        y_normals=None,
        weights=None,
        batch_reduction: Union[str, None] = "mean",
        point_reduction: str = "mean",
    ):
        """
        Chamfer distance between two pointclouds x and y.

        Args:
            x: Tensor of shape (N, P1, D) representing a batch of point clouds
            y: Tensor of shape (N, P2, D) representing a batch of point clouds
            x_lengths: Optional Tensor of shape (N,) giving the number of points in each cloud in x
            y_lengths: Optional Tensor of shape (N,) giving the number of points in each cloud in y
            x_normals: Optional Tensor of shape (N, P1, D)
            y_normals: Optional Tensor of shape (N, P2, D)
            weights: Optional Tensor of shape (N,) giving weights for batch elements
            batch_reduction: Reduction operation for the loss across the batch
            point_reduction: Reduction operation for the loss across the points

        Returns:
            cham_x, cham_y: Tensors giving the distances between pointclouds
        """
        _validate_chamfer_reduction_inputs(batch_reduction, point_reduction)

        x, x_lengths, x_normals = _handle_pointcloud_input(x, x_lengths, x_normals)
        y, y_lengths, y_normals = _handle_pointcloud_input(y, y_lengths, y_normals)

        N, P1, D = x.shape
        P2 = y.shape[1]

        # Check if inputs are heterogeneous and create a lengths mask
        is_x_heterogeneous = ops.ReduceAny()(x_lengths != P1)
        is_y_heterogeneous = ops.ReduceAny()(y_lengths != P2)
        
        # Create masks for heterogeneous inputs
        x_range = self.arange(Tensor(0, mindspore.int32), Tensor(P1, mindspore.int32), Tensor(1, mindspore.int32))
        y_range = self.arange(Tensor(0, mindspore.int32), Tensor(P2, mindspore.int32), Tensor(1, mindspore.int32))
        
        x_range_expanded = self.expand_dims(x_range, 0)  # (1, P1)
        y_range_expanded = self.expand_dims(y_range, 0)  # (1, P2)
        
        x_lengths_expanded = self.expand_dims(x_lengths, 1)  # (N, 1)
        y_lengths_expanded = self.expand_dims(y_lengths, 1)  # (N, 1)
        
        x_mask = self.greater_equal(x_range_expanded, x_lengths_expanded)  # (N, P1)
        y_mask = self.greater_equal(y_range_expanded, y_lengths_expanded)  # (N, P2)

        if y.shape[0] != N or y.shape[2] != D:
            raise ValueError("y does not have the correct shape.")
            
        if weights is not None:
            if weights.shape[0] != N:
                raise ValueError("weights must be of shape (N,).")
            if not ops.ReduceAll()(weights >= 0):
                raise ValueError("weights cannot be negative.")
            if weights.sum() == 0.0:
                weights = self.expand_dims(weights, 1)
                if batch_reduction in ["mean", "sum"]:
                    return (
                        (x.sum((1, 2)) * weights).sum() * 0.0,
                        (x.sum((1, 2)) * weights).sum() * 0.0,
                    )
                return ((x.sum((1, 2)) * weights) * 0.0, (x.sum((1, 2)) * weights) * 0.0)

        # Compute KNN
        x_nn = knn_points_mindspore(x, y, lengths1=x_lengths, lengths2=y_lengths, K=1)
        y_nn = knn_points_mindspore(y, x, lengths1=y_lengths, lengths2=x_lengths, K=1)

        cham_x = x_nn.dists[..., 0]  # (N, P1)
        cham_y = y_nn.dists[..., 0]  # (N, P2)

        # Apply masks for heterogeneous inputs
        if is_x_heterogeneous:
            cham_x = ops.Select()(x_mask, self.zeros(cham_x.shape, cham_x.dtype), cham_x)
        if is_y_heterogeneous:
            cham_y = ops.Select()(y_mask, self.zeros(cham_y.shape, cham_y.dtype), cham_y)

        if weights is not None:
            weights_expanded = self.expand_dims(weights, 1)
            cham_x *= weights_expanded
            cham_y *= weights_expanded

        return cham_x, cham_y, x_nn.idx[..., -1], y_nn.idx[..., -1]


class ChamferDistanceL1(nn.Cell):
    """Chamfer Distance with L1 norm."""
    
    def __init__(self):
        super(ChamferDistanceL1, self).__init__()
        self.chamfer_distance = ChamferDistance()
        self.abs = ops.Abs()
        self.mean = ops.ReduceMean()
        self.sum = ops.ReduceSum()
        
    def construct(self, x, y, x_lengths=None, y_lengths=None, x_normals=None, y_normals=None, weights=None):
        cham_x, cham_y, _, _ = self.chamfer_distance(x, y, x_lengths, y_lengths, x_normals, y_normals, weights)
        
        # Apply L1 norm
        cham_x_l1 = self.abs(cham_x)
        cham_y_l1 = self.abs(cham_y)
        
        # Reduce to scalar
        loss = self.mean(cham_x_l1) + self.mean(cham_y_l1)
        
        return loss


class ChamferDistanceL2(nn.Cell):
    """Chamfer Distance with L2 norm."""
    
    def __init__(self):
        super(ChamferDistanceL2, self).__init__()
        self.chamfer_distance = ChamferDistance()
        self.mean = ops.ReduceMean()
        
    def construct(self, x, y, x_lengths=None, y_lengths=None, x_normals=None, y_normals=None, weights=None):
        cham_x, cham_y, _, _ = self.chamfer_distance(x, y, x_lengths, y_lengths, x_normals, y_normals, weights)
        
        # L2 norm is already computed in chamfer_distance
        loss = self.mean(cham_x) + self.mean(cham_y)
        
        return loss
