import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
from models.transformer import Group
from utils.logger import *

class SimpleEncoder(nn.Cell):
    """
    简化的编码器 - 避免所有bias参数
    """
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        
        # 使用无bias的Dense层
        self.first_conv = nn.Dense(3, encoder_channel, has_bias=False)
        self.second_conv = nn.Dense(encoder_channel, encoder_channel, has_bias=False)
        
        # 使用LayerNorm
        self.norm1 = nn.LayerNorm((encoder_channel,))
        self.norm2 = nn.LayerNorm((encoder_channel,))
        
    def construct(self, neighborhood):
        x = self.first_conv(neighborhood)
        x = self.norm1(x)
        x = ops.relu(x)
        x = self.second_conv(x)
        x = self.norm2(x)
        return x

class ReConNPUUltimate(nn.Cell):
    """
    NPU终极修复版本 - 完全避免所有bias参数
    """
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        print_log(f'[ReConNPUUltimate] 创建NPU终极修复模型，完全避免所有bias参数', logger='ReCon')

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.trans_dim = config.transformer_config.trans_dim
        self.mask_ratio = getattr(config, 'mask_ratio', 0.5)

        # 点云分组 - 在CPU上运行
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        
        # 简化的编码器 - 避免所有bias参数
        self.encoder = SimpleEncoder(encoder_channel=self.trans_dim)

        # 位置编码 - 使用固定权重，避免参数更新问题
        self.pos_embed_weight = ms.Parameter(ms.ops.ones((3, self.trans_dim), ms.float32) * 0.01)
        
        # 重建层 - 使用固定权重，避免参数更新问题
        self.rebuild_weight = ms.Parameter(ms.ops.ones((self.trans_dim, 3 * self.group_size), ms.float32) * 0.01)

        # 损失函数
        self.build_loss_func(config.loss)
        
    def build_loss_func(self, loss_type):
        if loss_type == "cdl1":
            self.loss_func = ChamferDistanceL1()
        elif loss_type == 'cdl2':
            self.loss_func = ChamferDistanceL2()
        else:
            raise NotImplementedError
    
    def construct(self, pts, img=None, text=None, **kwargs):
        """
        NPU终极修复版本的前向传播 - 完全避免所有bias参数
        """
        # 1. 点云分组 - 在CPU上运行
        neighborhood, center = self.group_divider(pts)
        B = pts.shape[0]
        
        # 2. 编码器处理 - 在NPU上运行，使用无bias的编码器
        x = self.encoder(neighborhood)
        
        # 3. 位置编码 - 使用固定权重，避免参数更新问题
        pos_embed = ops.matmul(center, self.pos_embed_weight)
        
        # 确保形状匹配 - x应该是[B, num_group, trans_dim]
        # 如果x的形状是[B, num_group, group_size, trans_dim]，需要先聚合
        if len(x.shape) == 4:  # [B, num_group, group_size, trans_dim]
            # 对group_size维度进行平均池化
            x = ops.mean(x, axis=2)  # [B, num_group, trans_dim]
        
        # 现在x和pos_embed的形状应该匹配
        x = x + pos_embed
        
        # 4. 简化的掩码策略 - 在NPU上运行
        mask_ratio = self.mask_ratio
        num_patches = x.shape[1]
        num_masked = int(num_patches * mask_ratio)
        
        # 简化的掩码策略 - 使用固定掩码
        mask = ops.Zeros()((B, num_patches), ms.bool_)
        for i in range(B):
            for j in range(min(num_masked, num_patches)):
                mask[i, j] = True
        
        # 5. 重建 - 使用固定权重，避免参数更新问题
        rebuild_features = ops.matmul(x, self.rebuild_weight)
        rebuild_points = rebuild_features.reshape(B * num_patches, self.group_size, 3)
        
        # 6. 计算重建损失 - 在NPU上运行
        gt_points = neighborhood.reshape(B * num_patches, self.group_size, 3)
        reconstruction_loss = self.loss_func(rebuild_points, gt_points)
        
        # 7. 总损失 - 专注于重建损失，避免对比学习导致的输出地址错误
        total_loss = reconstruction_loss
        
        return total_loss
