"""
MindSpore版本的Chamfer Distance损失函数
实现点云重建的Chamfer Distance损失
"""

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common.initializer import Normal


class ChamferDistanceL1(nn.Cell):
    """Chamfer Distance L1损失函数 - MindSpore版本"""
    
    def __init__(self):
        super().__init__()
        self.reduce_min = ops.ReduceMin(keep_dims=False)
        self.reduce_sum = ops.ReduceSum(keep_dims=False)
        self.reduce_mean = ops.ReduceMean(keep_dims=False)
        self.square = ops.Square()
        self.expand_dims = ops.ExpandDims()
        # 移除不需要的broadcast_to操作
        
    def construct(self, pred, target):
        """
        计算Chamfer Distance L1损失
        
        Args:
            pred: (B, N, 3) 预测点云
            target: (B, M, 3) 目标点云
            
        Returns:
            loss: 标量损失值
        """
        B, N, _ = pred.shape
        _, M, _ = target.shape
        
        # 计算从pred到target的最小距离
        pred_expanded = self.expand_dims(pred, 2)  # (B, N, 1, 3)
        target_expanded = self.expand_dims(target, 1)  # (B, 1, M, 3)
        
        # 计算欧几里得距离
        dist_matrix = self.square(pred_expanded - target_expanded)  # (B, N, M, 3)
        dist_matrix = self.reduce_sum(dist_matrix, -1)  # (B, N, M)
        # 添加数值稳定性：避免数值溢出
        eps = 1e-8
        dist_matrix = dist_matrix + eps
        
        # 从pred到target的最小距离
        dist_pred_to_target = self.reduce_min(dist_matrix, 2)  # (B, N)
        loss_pred_to_target = self.reduce_mean(dist_pred_to_target, 1)  # (B,)
        
        # 从target到pred的最小距离
        dist_target_to_pred = self.reduce_min(dist_matrix, 1)  # (B, M)
        loss_target_to_pred = self.reduce_mean(dist_target_to_pred, 1)  # (B,)
        
        # 总损失
        total_loss = self.reduce_mean(loss_pred_to_target + loss_target_to_pred, 0)
        
        return total_loss


class ChamferDistanceL2(nn.Cell):
    """Chamfer Distance L2损失函数 - MindSpore版本"""
    
    def __init__(self):
        super().__init__()
        self.reduce_min = ops.ReduceMin(keep_dims=False)
        self.reduce_sum = ops.ReduceSum(keep_dims=False)
        self.reduce_mean = ops.ReduceMean(keep_dims=False)
        self.square = ops.Square()
        self.sqrt = ops.Sqrt()
        self.expand_dims = ops.ExpandDims()
        
    def construct(self, pred, target):
        """
        计算Chamfer Distance L2损失
        
        Args:
            pred: (B, N, 3) 预测点云
            target: (B, M, 3) 目标点云
            
        Returns:
            loss: 标量损失值
        """
        B, N, _ = pred.shape
        _, M, _ = target.shape
        
        # 计算从pred到target的最小距离
        pred_expanded = self.expand_dims(pred, 2)  # (B, N, 1, 3)
        target_expanded = self.expand_dims(target, 1)  # (B, 1, M, 3)
        
        # 计算欧几里得距离
        dist_matrix = self.square(pred_expanded - target_expanded)  # (B, N, M, 3)
        dist_matrix = self.reduce_sum(dist_matrix, -1)  # (B, N, M)
        # 添加数值稳定性：避免对很小的值开方
        eps = 1e-8
        dist_matrix = self.sqrt(dist_matrix + eps)  # (B, N, M)
        
        # 从pred到target的最小距离
        dist_pred_to_target = self.reduce_min(dist_matrix, 2)  # (B, N)
        loss_pred_to_target = self.reduce_mean(dist_pred_to_target, 1)  # (B,)
        
        # 从target到pred的最小距离
        dist_target_to_pred = self.reduce_min(dist_matrix, 1)  # (B, M)
        loss_target_to_pred = self.reduce_mean(dist_target_to_pred, 1)  # (B,)
        
        # 总损失
        total_loss = self.reduce_mean(loss_pred_to_target + loss_target_to_pred, 0)
        
        return total_loss


# 测试函数
def test_chamfer_distance():
    """测试Chamfer Distance损失函数"""
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建测试数据
    B, N, M = 2, 100, 100
    pred = Tensor(shape=(B, N, 3), dtype=ms.float32, init=Normal())
    target = Tensor(shape=(B, M, 3), dtype=ms.float32, init=Normal())
    
    # 测试L1损失
    chamfer_l1 = ChamferDistanceL1()
    loss_l1 = chamfer_l1(pred, target)
    print(f"Chamfer Distance L1 Loss: {loss_l1}")
    
    # 测试L2损失
    chamfer_l2 = ChamferDistanceL2()
    loss_l2 = chamfer_l2(pred, target)
    print(f"Chamfer Distance L2 Loss: {loss_l2}")


if __name__ == "__main__":
    test_chamfer_distance()
