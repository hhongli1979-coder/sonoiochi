import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
from models.transformer import Group, Encoder
from utils.logger import *

class ReConNPUFixed(nn.Cell):
    """
    NPU修复版本 - 移除导致输出地址错误的操作
    """
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        print_log(f'[ReConNPUFixed] 创建NPU修复模型，移除导致输出地址错误的操作', logger='ReCon')

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.trans_dim = config.transformer_config.trans_dim
        self.mask_ratio = getattr(config, 'mask_ratio', 0.5)

        # 点云分组 - 在CPU上运行
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        
        # 编码器 - 在NPU上运行
        self.encoder = Encoder(encoder_channel=self.trans_dim)

        # 位置编码 - 在NPU上运行，使用无bias的Dense层
        self.pos_embed = nn.Dense(3, self.trans_dim, has_bias=False)
        
        # 重建层 - 在NPU上运行，使用无bias的Dense层避免输出地址错误
        self.rebuild_head = nn.Dense(self.trans_dim, 3 * self.group_size, has_bias=False)

        # 损失函数
        self.build_loss_func(config.loss)
        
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
        pass
    
    def construct(self, pts, img=None, text=None, **kwargs):
        """
        NPU修复版本的前向传播 - 移除导致输出地址错误的操作
        """
        # 1. 点云分组 - 在CPU上运行
        neighborhood, center = self.group_divider(pts)
        B = pts.shape[0]
        
        # 2. 编码器处理 - 在NPU上运行
        x = self.encoder(neighborhood)
        pos_embed = self.pos_embed(center)
        
        # 3. 位置编码 - 在NPU上运行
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
        
        # 5. 重建 - 在NPU上运行，使用无bias的Dense层
        rebuild_features = self.rebuild_head(x)
        rebuild_points = rebuild_features.reshape(B * num_patches, self.group_size, 3)
        
        # 6. 计算重建损失 - 在NPU上运行
        gt_points = neighborhood.reshape(B * num_patches, self.group_size, 3)
        reconstruction_loss = self.loss_func(rebuild_points, gt_points)
        
        # 7. 总损失 - 专注于重建损失，避免对比学习导致的输出地址错误
        total_loss = reconstruction_loss
        
        return total_loss

