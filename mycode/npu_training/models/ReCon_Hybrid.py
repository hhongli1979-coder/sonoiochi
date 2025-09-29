import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common.initializer import Normal, Zero, One
from .build import MODELS
from utils.logger import *
import random
import numpy as np
from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
from models.transformer import Group, Encoder, TransformerEncoder, TransformerDecoder
from models.CrossModal import TextTransformer as TextEncoder
from models.CrossModal import VisionTransformer as ImageEncoder


# 混合CPU/NPU的ReCon模型 - 专门为NPU优化
@MODELS.register_module()
class ReConHybrid(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        
        # 基础配置
        self.mask_ratio = config.transformer_config.mask_ratio
        self.trans_dim = config.transformer_config.trans_dim
        self.depth = config.transformer_config.depth
        self.num_heads = config.transformer_config.num_heads
        self.group_size = config.group_size
        self.num_group = config.num_group
        
        print_log(f'[ReConHybrid] 创建混合CPU/NPU模型，专门为NPU优化', logger='ReCon')
        
        # 1. 点云分组器 - 在CPU上运行（NPU兼容性更好）
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        
        # 2. 简化的编码器 - 在NPU上运行
        self.encoder_dims = config.transformer_config.encoder_dims
        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        
        # 位置嵌入 - 在NPU上运行
        self.pos_embed = nn.SequentialCell(
            nn.Dense(3, 128),
            nn.GELU(),
            nn.Dense(128, self.trans_dim),
        )
        
        # 简化的Transformer编码器 - 在NPU上运行，但使用更简单的结构
        self.encoder_layers = nn.CellList()
        for i in range(min(self.depth, 2)):  # 只使用2层，避免NPU问题
            layer = nn.TransformerEncoderLayer(
                d_model=self.trans_dim,
                nhead=self.num_heads,
                dim_feedforward=self.trans_dim * 2,  # 减少维度
                dropout=0.1,
                batch_first=True
            )
            # 为每个层设置唯一名称
            for name, param in layer.parameters_and_names():
                param.name = f"encoder_layer_{i}_{name}"
            self.encoder_layers.append(layer)
        
        # 简化的重建层 - 在NPU上运行
        self.rebuild_head = nn.SequentialCell(
            nn.Dense(self.trans_dim, self.trans_dim),
            nn.GELU(),
            nn.Dense(self.trans_dim, 3 * self.group_size)
        )
        
        # 简化的损失函数
        self.build_loss_func(config.loss)
        
        # 暂时完全禁用对比学习，专注于核心重建功能
        # 对比学习功能将在NPU兼容性问题解决后重新启用
        # self.contrastive_proj = nn.Dense(self.trans_dim, 64)
        
        # 初始化参数
        self._init_weights()
        
    def build_loss_func(self, loss_type):
        if loss_type == "cdl1":
            self.loss_func = ChamferDistanceL1()
        elif loss_type == 'cdl2':
            self.loss_func = ChamferDistanceL2()
        else:
            raise NotImplementedError
    
    def _init_weights(self):
        """简化的权重初始化"""
        # 使用MindSpore的默认初始化，避免复杂的权重初始化错误
        pass
    
    def construct(self, pts, img=None, text=None, **kwargs):
        """
        混合CPU/NPU前向传播 - 确保所有参数参与计算
        """
        # 1. 点云分组 - 在CPU上运行
        neighborhood, center = self.group_divider(pts)
        B = pts.shape[0]
        
        # 2. 编码器处理 - 在NPU上运行
        # 将分组后的点云传递给编码器
        x = self.encoder(neighborhood)
        pos_embed = self.pos_embed(center)
        
        # 3. Transformer编码器 - 在NPU上运行
        x = x + pos_embed  # 位置编码
        
        # 使用简化的编码器
        for layer in self.encoder_layers:
            x = layer(x)  # 自注意力
        
        # 4. 简化的掩码策略 - 在NPU上运行
        mask_ratio = self.mask_ratio
        num_patches = x.shape[1]
        num_masked = int(num_patches * mask_ratio)
        
        # 简化的掩码策略 - 使用固定掩码避免RandomChoice问题
        mask = ops.Zeros()((B, num_patches), ms.bool_)
        # 对每个批次，掩码前num_masked个patch
        for i in range(B):
            for j in range(min(num_masked, num_patches)):
                mask[i, j] = True
        
        # 5. 重建 - 在NPU上运行
        rebuild_features = self.rebuild_head(x)
        rebuild_points = rebuild_features.reshape(B * num_patches, self.group_size, 3)
        
        # 6. 计算重建损失 - 在NPU上运行
        gt_points = neighborhood.reshape(B * num_patches, self.group_size, 3)
        reconstruction_loss = self.loss_func(rebuild_points, gt_points)
        
        # 7. 暂时完全禁用对比学习，专注于核心重建功能
        # 对比学习功能将在NPU兼容性问题解决后重新启用
        
        # 8. 总损失 - 专注于核心重建功能
        total_loss = reconstruction_loss
        
        return total_loss
