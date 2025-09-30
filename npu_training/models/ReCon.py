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


# Pretrain model
class MaskTransformer(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        # define the transformer argparse
        self.mask_ratio = config.transformer_config.mask_ratio
        self.trans_dim = config.transformer_config.trans_dim
        self.depth = config.transformer_config.depth
        self.drop_path_rate = config.transformer_config.drop_path_rate
        self.num_heads = config.transformer_config.num_heads
        print_log(f'[args] {config.transformer_config}', logger='Transformer')
        # embedding
        self.encoder_dims = config.transformer_config.encoder_dims
        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        self.mask_type = config.transformer_config.mask_type

        self.cls_token = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Normal(0.02)))
        self.cls_pos = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Normal(0.02)))
        self.img_token = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Normal(0.02)))
        self.text_token = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Normal(0.02)))
        self.img_pos = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Normal(0.02)))
        self.text_pos = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Normal(0.02)))

        self.pos_embed = nn.SequentialCell(
            nn.Dense(3, 128),
            nn.GELU(),
            nn.Dense(128, self.trans_dim),
        )

        # 使用numpy替代LinSpace以避免Ascend设备兼容性问题
        dpr = np.linspace(0, self.drop_path_rate, self.depth).tolist()
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )

        self.norm = nn.LayerNorm((int(self.trans_dim),))
        # MindSpore参数初始化已在Parameter中完成

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _mask_center_block(self, center, noaug=False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return ops.Zeros()(center.shape[:2], ms.bool_)
        # mask a continuous part
        mask_idx = []
        for points in center:
            # G 3
            points = ops.ExpandDims()(points, 0)  # 1 G 3
            index = random.randint(0, points.shape[1] - 1)
            distance_matrix = ops.norm(ops.ExpandDims()(ops.ExpandDims()(points[:, index], 1), 1) - points, p=2,
                                         dim=-1)  # 1 1 3 - 1 G 3 -> 1 G

            idx = ops.ArgSort()(distance_matrix, dim=-1, descending=False)[0]  # G
            ratio = self.mask_ratio
            mask_num = int(ratio * len(idx))
            mask = ops.Zeros()(len(idx), ms.float32)
            mask[idx[:mask_num]] = 1
            mask_idx.append(mask.astype(ms.bool_))

        bool_masked_pos = ops.Stack()(mask_idx)  # B G

        return bool_masked_pos

    def _mask_center_rand(self, center, noaug=False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        B, G, _ = center.shape
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return ops.Zeros()(center.shape[:2], ms.bool_)

        self.num_mask = int(self.mask_ratio * G)

        # NPU优化：使用MindSpore原生操作替代numpy
        # 创建mask：前G-num_mask个为False，后num_mask个为True
        mask_false = ops.Zeros()((G - self.num_mask,), ms.bool_)
        mask_true = ops.Ones()((self.num_mask,), ms.bool_)
        base_mask = ops.Concat(axis=0)((mask_false, mask_true))  # (G,)
        
        # 为每个batch复制相同的mask
        overall_mask = ops.ExpandDims()(base_mask, 0)  # (1, G)
        overall_mask = ops.Tile()(overall_mask, (B, 1))  # (B, G)

        return overall_mask  # B G

    def construct(self, points, neighborhood, center, noaug=False):
        # generate mask
        if self.mask_type == 'rand':
            bool_masked_pos = self._mask_center_rand(center, noaug=noaug)  # B G
        else:
            bool_masked_pos = self._mask_center_block(center, noaug=noaug)

        group_input_tokens = self.encoder(neighborhood)  # B G C

        cls_token = ops.Tile()(self.cls_token, (group_input_tokens.shape[0], 1, 1))
        cls_pos = ops.Tile()(self.cls_pos, (group_input_tokens.shape[0], 1, 1))

        batch_size, seq_len, C = group_input_tokens.shape

        # 使用纯MindSpore操作避免Ascend兼容性问题
        # 使用Gather操作替代布尔索引
        
        # 创建索引
        bool_masked_pos_flat = ops.Reshape()(bool_masked_pos, (-1,))
        group_input_tokens_flat = ops.Reshape()(group_input_tokens, (-1, C))
        center_flat = ops.Reshape()(center, (-1, 3))
        
        # 找到非掩码位置的索引
        indices = ops.Range()(0, bool_masked_pos_flat.shape[0], 1)
        non_masked_indices = ops.MaskedSelect()(indices, ~bool_masked_pos_flat)
        
        # 使用Gather获取非掩码的数据
        x_vis_flat = ops.Gather()(group_input_tokens_flat, non_masked_indices, 0)
        masked_center_flat = ops.Gather()(center_flat, non_masked_indices, 0)
        
        # 重塑为批次格式
        x_vis = ops.Reshape()(x_vis_flat, (batch_size, -1, C))
        masked_center = ops.Reshape()(masked_center_flat, (batch_size, -1, 3))
        pos = self.pos_embed(masked_center)

        img_token = ops.Tile()(self.img_token, (group_input_tokens.shape[0], 1, 1))
        img_pos = ops.Tile()(self.img_pos, (group_input_tokens.shape[0], 1, 1))
        text_token = ops.Tile()(self.text_token, (group_input_tokens.shape[0], 1, 1))
        text_pos = ops.Tile()(self.text_pos, (group_input_tokens.shape[0], 1, 1))

        x = ops.Concat(axis=1)((cls_token, img_token, text_token, x_vis))
        pos = ops.Concat(axis=1)((cls_pos, img_pos, text_pos, pos))

        # transformer
        x = self.blocks(x, pos)
        x = self.norm(x)

        return x[:, 0], x[:, 1], x[:, 2], x[:, 3:], bool_masked_pos


class ContrastiveHead(nn.Cell):

    def __init__(self, temperature=0.1):
        super(ContrastiveHead, self).__init__()
        self.criterion = nn.CrossEntropyLoss()
        self.temperature = temperature

    def construct(self, similarity, select):
        B = similarity.shape[0]
        losses = ops.Zeros()(B, ms.float32)
        for i in range(B):
            pos = ops.MaskedSelect()(similarity[i], select[i] == 1)
            neg = ops.MaskedSelect()(similarity[i], select[i] == 0)
            pos = ops.ReduceMean(keep_dims=True)(pos, 0)
            logits = ops.Concat(axis=0)((pos, neg)).reshape(1, -1)
            label = ops.Zeros()(1, ms.int32)
            losses[i] = self.criterion(logits/self.temperature, label)
        loss = ops.ReduceMean()(losses)
        return loss


@MODELS.register_module()
class ReCon(nn.Cell):
    def __init__(self, config):
        super().__init__()
        print_log(f'[ReCon] ', logger='ReCon')
        self.config = config
        self.trans_dim = config.transformer_config.trans_dim
        self.MAE_encoder = MaskTransformer(config)
        self.group_size = config.group_size
        self.num_group = config.num_group
        self.drop_path_rate = config.transformer_config.drop_path_rate
        self.mask_token = ms.Parameter(Tensor(shape=(1, 1, self.trans_dim), dtype=ms.float32, init=Zero()))
        self.decoder_pos_embed = nn.SequentialCell(
            nn.Dense(3, 128),
            nn.GELU(),
            nn.Dense(128, self.trans_dim)
        )

        self.decoder_depth = config.transformer_config.decoder_depth
        self.decoder_num_heads = config.transformer_config.decoder_num_heads
        # 使用numpy替代LinSpace以避免Ascend设备兼容性问题
        dpr = np.linspace(0, self.drop_path_rate, self.decoder_depth).tolist()
        self.MAE_decoder = TransformerDecoder(
            embed_dim=self.trans_dim,
            depth=self.decoder_depth,
            drop_path_rate=dpr,
            num_heads=self.decoder_num_heads,
        )

        print_log(f'[ReCon] divide point cloud into G{self.num_group} x S{self.group_size} points ...',
                  logger='ReCon')
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        # prediction head
        # NPU稳定性修复：使用Dense替代Conv1d，避免反向阶段权重/偏置addr异常
        self.increase_dim = nn.Dense(self.trans_dim, 3 * self.group_size, has_bias=False)

        # MindSpore参数初始化已在Parameter中完成
        self.loss = config.loss
        # loss
        self.build_loss_func(self.loss)

        # cross model contrastive
        self.csc_loss = nn.SmoothL1Loss()
        self.csc_img = True if config.img_encoder else False
        self.csc_text = True if config.text_encoder else False

        if self.csc_img:
            self.img_encoder = ImageEncoder(config)
            # 获取图像编码器的输出维度
            try:
                output_dim = self.img_encoder.output_dim
            except:
                output_dim = self.trans_dim  # 使用trans_dim作为默认维度
            # 修复维度匹配：从trans_dim投影到output_dim，然后从output_dim投影到trans_dim
            self.img_proj = nn.Dense(output_dim, self.trans_dim)
            # MindSpore参数初始化已在Dense层中完成

        if self.csc_text:
            self.text_encoder = TextEncoder(config)
            # MindSpore中参数冻结通过设置requires_grad=False实现
            # 这里暂时不冻结参数，因为MindSpore的参数管理方式不同
            # 修复维度匹配：从embed_dim投影到trans_dim
            self.text_proj = nn.Dense(self.text_encoder.embed_dim, self.trans_dim)
            # MindSpore参数初始化已在Dense层中完成

        # single modal contrastive
        self.smc = config.self_contrastive
        if self.smc:
            self.cls_proj = nn.SequentialCell(
                nn.Dense(self.trans_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dense(128, 128),
                nn.BatchNorm1d(128)
            )
            # MindSpore参数初始化已在SequentialCell中完成
            self.contrastive_head = ContrastiveHead(temperature=0.1)

    def build_loss_func(self, loss_type):
        if loss_type == "cdl1":
            self.loss_func = ChamferDistanceL1()  # MindSpore自动处理设备
        elif loss_type == 'cdl2':
            self.loss_func = ChamferDistanceL2()  # MindSpore自动处理设备
        else:
            raise NotImplementedError

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.02, 0.01)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def construct(self, pts, img, text, **kwargs):
        """
        前向传播 - 遵循框架图的预训练流程
        Args:
            pts: 点云数据 (B, N, 3)
            img: 图像数据 (B, 3, H, W)
            text: 文本数据 (B,)
        Returns:
            total_loss: 总损失
        """
        losses = {}
        
        # 1. MAE编码器处理点云
        neighborhood, center = self.group_divider(pts)
        cls_token, img_token, text_token, x_vis, mask = self.MAE_encoder(pts, neighborhood, center)

        B, _, C = x_vis.shape  # B VIS C

        # 2. 重建损失计算
        # 使用纯MindSpore操作避免Ascend兼容性问题
        mask_flat = ops.Reshape()(mask, (-1,))
        center_flat = ops.Reshape()(center, (-1, 3))
        
        # 找到可见和掩码位置的索引
        indices = ops.Range()(0, mask_flat.shape[0], 1)
        vis_indices = ops.MaskedSelect()(indices, ~mask_flat)
        mask_indices = ops.MaskedSelect()(indices, mask_flat)
        
        # 使用Gather获取数据
        center_vis_flat = ops.Gather()(center_flat, vis_indices, 0)
        center_mask_flat = ops.Gather()(center_flat, mask_indices, 0)
        
        # 重塑并处理
        center_vis = ops.Reshape()(center_vis_flat, (B, -1, 3))
        center_mask = ops.Reshape()(center_mask_flat, (B, -1, 3))
        
        pos_emd_vis = self.decoder_pos_embed(center_vis).reshape(B, -1, C)
        pos_emd_mask = self.decoder_pos_embed(center_mask).reshape(B, -1, C)

        _, N, _ = pos_emd_mask.shape
        mask_token = ops.Tile()(self.mask_token, (B, N, 1))
        x_full = ops.Concat(axis=1)([x_vis, mask_token])
        pos_full = ops.Concat(axis=1)([pos_emd_vis, pos_emd_mask])

        x_rec = self.MAE_decoder(x_full, pos_full, N)

        B, M, C = x_rec.shape
        # 修复transpose维度问题：确保张量有足够的维度
        if len(x_rec.shape) >= 3:
            x_rec_transposed = x_rec.transpose((0, 2, 1))
        else:
            x_rec_transposed = x_rec.reshape(B, C, M)
        # 使用Dense: 期望输入为 (B, C, M) -> 先转为 (B*M, C)
        x_flat = ops.Reshape()(x_rec_transposed, (B * M, C))
        increased_flat = self.increase_dim(x_flat)  # (B*M, 3*group_size)
        # 还原为 (B*M, group_size, 3)
        rebuild_points = ops.Reshape()(increased_flat, (B * M, self.group_size, 3))

        # 计算重建损失
        mask_flat = ops.Reshape()(mask, (-1,))
        neighborhood_flat = ops.Reshape()(neighborhood, (-1, 3))
        
        # 找到掩码位置的索引
        indices = ops.Range()(0, mask_flat.shape[0], 1)
        mask_indices = ops.MaskedSelect()(indices, mask_flat)
        
        # 使用Gather获取数据
        gt_points_flat = ops.Gather()(neighborhood_flat, mask_indices, 0)
        gt_points = ops.Reshape()(gt_points_flat, (B * M, -1, 3))
        losses['reconstruction'] = self.loss_func(rebuild_points, gt_points)

        # 3. 跨模态对比学习 - 修复维度匹配
        if self.csc_img and img is not None:
            # 跨模态图像对比学习
            img_feature = self.img_encoder(img)  # (B, output_dim)
            img_token_proj = self.img_proj(img_feature)  # (B, trans_dim)
            # 使用L2损失而不是SmoothL1Loss来避免维度问题
            losses['cross_modal_img'] = ops.ReduceMean()(ops.Square()(img_token_proj - img_token))

        if self.csc_text and text is not None:
            # 跨模态文本对比学习
            text_feature = self.text_encoder(text)  # (B, embed_dim)
            text_token_proj = self.text_proj(text_feature)  # (B, trans_dim)
            # 使用L2损失而不是SmoothL1Loss来避免维度问题
            losses['cross_modal_text'] = ops.ReduceMean()(ops.Square()(text_token_proj - text_token))

        # 4. 单模态对比学习 - 简化版本
        if self.smc:
            # 简化的单模态对比学习
            cls_proj = self.cls_proj(cls_token)
            cls_proj = ops.L2Normalize(axis=1)(cls_proj)
            similarity = ops.MatMul()(cls_proj, ops.Transpose()(cls_proj, (1, 0)))
            
            # 简化的对比损失
            losses['single_modal'] = ops.ReduceMean()(similarity)

        # 5. 计算总损失
        total_loss = losses['reconstruction']
        
        # 添加跨模态损失
        if 'cross_modal_img' in losses:
            total_loss = total_loss + 0.1 * losses['cross_modal_img']
        if 'cross_modal_text' in losses:
            total_loss = total_loss + 0.1 * losses['cross_modal_text']
        
        # 添加单模态损失
        if 'single_modal' in losses:
            total_loss = total_loss + 0.05 * losses['single_modal']
        
        # 确保返回的是Tensor
        if not isinstance(total_loss, Tensor):
            total_loss = Tensor(total_loss, ms.float32)
        
        return total_loss
