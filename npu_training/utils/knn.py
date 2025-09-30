import mindspore as ms
import mindspore.ops as ops


def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, C = src.shape
    _, M, _ = dst.shape
    
    # 使用广播计算距离
    # 扩展维度以便广播
    src_expanded = ops.ExpandDims()(src, 2)  # (B, N, 1, C)
    dst_expanded = ops.ExpandDims()(dst, 1)  # (B, 1, M, C)
    
    # 计算欧几里得距离
    diff = src_expanded - dst_expanded  # (B, N, M, C)
    dist = ops.ReduceSum(keep_dims=False)(ops.Square()(diff), -1)  # (B, N, M)
    
    return dist 


def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = ops.TopK(sorted=False)(sqrdists, nsample)
    return group_idx