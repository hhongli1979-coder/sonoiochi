import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
from mindspore.common.initializer import Normal, Zero, One, XavierUniform
from .build import MODELS
from utils import misc
from utils.logger import *
from utils.knn import knn_point
from utils.checkpoint import get_missing_parameters_message, get_unexpected_parameters_message
from models.CrossModal import TextTransformer as TextEncoder
from models.CrossModal import VisionTransformer as ImageEncoder


# MindSpore版本的DropPath实现
class DropPath(nn.Cell):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob
        self.keep_prob = 1.0 - drop_prob

    def construct(self, x):
        if self.drop_prob == 0.:
            return x
        # 在MindSpore中实现dropout
        dropout_output = ops.Dropout(keep_prob=self.keep_prob)(x)
        # 如果返回的是元组，取第一个元素
        if isinstance(dropout_output, tuple):
            return dropout_output[0]
        return dropout_output


class Encoder(nn.Cell):  # Embedding module
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.SequentialCell(
            nn.Conv1d(3, 128, 1, has_bias=True),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, 1, has_bias=True)
        )
        self.second_conv = nn.SequentialCell(
            nn.Conv1d(512, 512, 1, has_bias=True),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Conv1d(512, self.encoder_channel, 1, has_bias=True)
        )

    def construct(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        # 修复transpose维度问题：确保张量有足够的维度
        if len(point_groups.shape) >= 3:
            feature = self.first_conv(point_groups.transpose((0, 2, 1)))  # BG 256 n
        else:
            # 如果维度不足，先reshape
            point_groups = point_groups.reshape(bs * g, n, 3)
            feature = self.first_conv(point_groups.transpose((0, 2, 1)))  # BG 256 n
        feature_global = ops.ReduceMax(keep_dims=True)(feature, 2)  # BG 256 1
        feature_global_expanded = ops.broadcast_to(feature_global, feature.shape)
        feature = ops.Concat(axis=1)([feature_global_expanded, feature])  # BG 512 n
        feature = self.second_conv(feature)  # BG 1024 n
        feature_global = ops.ReduceMax(keep_dims=False)(feature, 2)  # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)


class Group(nn.Cell):  # 极简点云分组 - 避免所有复杂操作
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size

    def construct(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        
        # 使用最简单的分组方法：直接均匀分割
        # 计算每个分组应该包含的点数
        points_per_group = num_points // self.num_group
        
        # 创建分组结果张量 - 使用固定的形状
        neighborhood = ops.Zeros()((batch_size, self.num_group, self.group_size, 3), xyz.dtype)
        center = ops.Zeros()((batch_size, self.num_group, 3), xyz.dtype)
        
        # 使用最简单的MindSpore操作进行分组
        for i in range(self.num_group):
            start_idx = i * points_per_group
            end_idx = min(start_idx + self.group_size, num_points)
            
            if end_idx > start_idx:
                # 获取当前分组的点云
                group_points = xyz[:, start_idx:end_idx, :]  # B, actual_size, 3
                
                # 计算分组中心
                group_center = ops.ReduceMean(keep_dims=False)(group_points, 1)  # B, 3
                center[:, i, :] = group_center
                
                # 如果点数不足，用最后一个点填充
                if group_points.shape[1] < self.group_size:
                    # 计算需要填充的点数
                    pad_size = self.group_size - group_points.shape[1]
                    # 使用最后一个点进行填充
                    last_point = group_points[:, -1:, :]  # B, 1, 3
                    pad_points = ops.Tile()(last_point, (1, pad_size, 1))  # B, pad_size, 3
                    group_points = ops.Concat(axis=1)([group_points, pad_points])
                
                # 归一化：减去中心点
                group_center_expanded = ops.ExpandDims()(group_center, 1)  # B, 1, 3
                normalized_points = group_points - group_center_expanded
                neighborhood[:, i, :, :] = normalized_points
            else:
                # 如果分组为空，使用零填充
                center[:, i, :] = ops.Zeros()((batch_size, 3), xyz.dtype)
                neighborhood[:, i, :, :] = ops.Zeros()((batch_size, self.group_size, 3), xyz.dtype)
        
        return neighborhood, center


# Transformers
class Mlp(nn.Cell):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Dense(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Dense(hidden_features, out_features)
        self.drop = nn.Dropout(p=drop)

    def construct(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Cell):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Dense(dim, dim * 3, has_bias=qkv_bias)
        self.attn_drop = nn.Dropout(p=attn_drop)
        self.proj = nn.Dense(dim, dim)
        self.proj_drop = nn.Dropout(p=proj_drop)

    def construct(self, x):
        # 确保x是3维张量，如果不是则抛出错误
        if len(x.shape) != 3:
            raise ValueError(f"Attention expects 3D input tensor, got shape: {x.shape}")
        
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = ops.Transpose()(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ ops.Transpose()(k, (0, 1, 3, 2))) * self.scale
        attn = ops.Softmax(axis=-1)(attn)
        attn = self.attn_drop(attn)

        x = ops.Transpose()(attn @ v, (0, 2, 1, 3)).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class CrossAttention(nn.Cell):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Dense(dim, dim, has_bias=qkv_bias)
        self.kv = nn.Dense(dim, dim * 2, has_bias=qkv_bias)
        self.attn_drop = nn.Dropout(p=attn_drop)
        self.proj = nn.Dense(dim, dim)
        self.proj_drop = nn.Dropout(p=proj_drop)

    def construct(self, x, y):
        # 确保x和y都是3维张量
        if len(x.shape) != 3:
            raise ValueError(f"CrossAttention expects 3D input tensor x, got shape: {x.shape}")
        if len(y.shape) != 3:
            raise ValueError(f"CrossAttention expects 3D input tensor y, got shape: {y.shape}")
        
        B, N, C = y.shape
        kv = self.kv(y).reshape(B, N, 2, self.num_heads, C // self.num_heads)
        kv = ops.Transpose()(kv, (2, 0, 3, 1, 4))
        k, v = kv[0], kv[1]
        
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads)
        q = ops.Transpose()(q, (0, 2, 1, 3))

        attn = (q @ ops.Transpose()(k, (0, 1, 3, 2))) * self.scale
        attn = ops.Softmax(axis=-1)(attn)
        attn = self.attn_drop(attn)

        x = ops.Transpose()(attn @ v, (0, 2, 1, 3)).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class Block(nn.Cell):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., with_contrast=False, finetune=False, act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer((dim,))

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer((dim,))
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.with_contrast = with_contrast
        self.finetune = finetune
        if self.with_contrast:
            self.norm1_contrast = norm_layer((dim,))
            self.norm2_contrast = norm_layer((dim,))
            self.mlp_contrast = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
            self.attn_contrast = CrossAttention(
                dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def construct(self, x):
        if self.with_contrast:
            print(f"[DEBUG] Block input x shape: {x.shape}")
            cls = x[:, :3]
            vis_x = x[:, 3:]
            print(f"[DEBUG] cls shape: {cls.shape}, vis_x shape: {vis_x.shape}")

            cls = self.norm1_contrast(cls)
            vis_x = self.norm1(vis_x)
            if self.finetune:
                cls = cls + self.drop_path(self.attn_contrast(cls, vis_x))
            else:
                cls = cls + self.drop_path(self.attn_contrast(cls, vis_x))
            vis_x = vis_x + self.drop_path(self.attn(vis_x))

            cls = self.norm2_contrast(cls)
            vis_x = self.norm2(vis_x)
            cls = cls + self.drop_path(self.mlp_contrast(cls))
            vis_x = vis_x + self.drop_path(self.mlp(vis_x))
            
            x = ops.Concat(axis=1)((cls, vis_x))
            print(f"[DEBUG] After concat - x shape: {x.shape}")
        else:
                    norm1_out = self.norm1(x)
        attn_out = self.attn(norm1_out)
        drop_path1_out = self.drop_path(attn_out)
        x = x + drop_path1_out
        
        norm2_out = self.norm2(x)
        mlp_out = self.mlp(norm2_out)
        drop_path2_out = self.drop_path(mlp_out)
        x = x + drop_path2_out

        return x


class TransformerEncoder(nn.Cell):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., finetune=False):
        super().__init__()

        self.blocks = nn.CellList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, with_contrast=False, finetune=finetune,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])

    def construct(self, x, pos):
        for i, block in enumerate(self.blocks):
            x = block(x + pos)
        return x


class TransformerDecoder(nn.Cell):
    def __init__(self, embed_dim=384, depth=4, num_heads=6, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.blocks = nn.CellList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, with_contrast=False,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])
        self.norm = norm_layer((embed_dim,))
        self.head = nn.Identity()

        # self.apply(self._init_weights)  # 暂时注释掉，因为MindSpore中参数初始化已在各层中完成

    def _init_weights(self, m):
        if isinstance(m, nn.Dense):
            # MindSpore中参数初始化已在Dense层中完成
            pass
        elif isinstance(m, nn.LayerNorm):
            # MindSpore中参数初始化已在LayerNorm层中完成
            pass

    def construct(self, x, pos, return_token_num):
        for _, block in enumerate(self.blocks):
            x = block(x + pos)

        x = self.head(self.norm(x[:, -return_token_num:]))  # only return the mask tokens predict pixel
        return x


# finetune model
@MODELS.register_module()
class PointTransformer(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        self.type = config.type

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.cls_dim = config.cls_dim
        self.num_heads = config.num_heads

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.encoder_dims = config.encoder_dims

        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        self.encoder = Encoder(encoder_channel=self.encoder_dims)

        self.cls_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.cls_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.img_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.text_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.img_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.text_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        # 使用numpy替代LinSpace以避免Ascend设备兼容性问题
        import numpy as np
        dpr = np.linspace(0, self.drop_path_rate, self.depth).tolist()
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
            finetune=True,
        )

        self.norm = nn.LayerNorm((self.trans_dim,))

        if self.type == "linear":
            self.cls_head_finetune = nn.Sequential(
                nn.Linear(self.trans_dim * 4, self.cls_dim)
            )
        else:
                    self.cls_head_finetune = nn.Sequential(
            nn.Linear(self.trans_dim * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, self.cls_dim)
        )

        self.build_loss_func()

        # MindSpore parameters are initialized automatically

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.shape[0])
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path, log=True):
        if bert_ckpt_path is not None:
            ckpt = ms.load_checkpoint(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder'):
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)
            if log:
                if incompatible.missing_keys:
                    print_log('missing_keys', logger='Transformer')
                    print_log(
                        get_missing_parameters_message(incompatible.missing_keys),
                        logger='Transformer'
                    )
                if incompatible.unexpected_keys:
                    print_log('unexpected_keys', logger='Transformer')
                    print_log(
                        get_unexpected_parameters_message(incompatible.unexpected_keys),
                        logger='Transformer'
                    )

                print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')
        else:
            print_log('Training from scratch!!!', logger='Transformer')
            # self.apply(self._init_weights)  # 暂时注释掉，因为MindSpore中参数初始化已在各层中完成

    def _init_weights(self, m):
        # MindSpore中参数初始化已在各层中完成
        pass

    def construct(self, pts):

        neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N

        cls_token = ops.Tile()(self.cls_token, (group_input_tokens.shape[0], 1, 1))
        cls_pos = ops.Tile()(self.cls_pos, (group_input_tokens.shape[0], 1, 1))
        img_token = ops.Tile()(self.img_token, (group_input_tokens.shape[0], 1, 1))
        img_pos = ops.Tile()(self.img_pos, (group_input_tokens.shape[0], 1, 1))
        text_token = ops.Tile()(self.text_token, (group_input_tokens.shape[0], 1, 1))
        text_pos = ops.Tile()(self.text_pos, (group_input_tokens.shape[0], 1, 1))

        pos = self.pos_embed(center)

        x = ops.Concat(axis=1)((cls_token, img_token, text_token, group_input_tokens))

        pos = ops.Concat(axis=1)((cls_pos, img_pos, text_pos, pos))
        # transformer
        x = self.blocks(x, pos)
        x = self.norm(x)
        # 确保x有足够的token用于索引
        if x.shape[1] < 3:
            print(f"[WARNING] x shape {x.shape} has fewer than 3 tokens, padding with zeros")
            # 如果token数量不足，用零填充
            padding = ops.Zeros()((x.shape[0], 3 - x.shape[1], x.shape[2]), x.dtype)
            x = ops.Concat(axis=1)((x, padding))
        
        concat_f = ops.Concat(axis=-1)([x[:, 0], x[:, 1], x[:, 2], ops.ReduceMax(keep_dims=False)(x[:, 3:], 1)[0]])
        ret = self.cls_head_finetune(concat_f)
        return ret


# zeroshot model
@MODELS.register_module()
class PointTransformerZeroShot(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        self.type = config.type

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.num_heads = config.num_heads

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.encoder_dims = config.encoder_dims

        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        self.encoder = Encoder(encoder_channel=self.encoder_dims)

        self.cls_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.cls_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.img_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.text_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.img_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.text_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        # 使用numpy替代LinSpace以避免Ascend设备兼容性问题
        dpr = np.linspace(0, self.drop_path_rate, self.depth).tolist()
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
            finetune=True,
        )

        self.norm = nn.LayerNorm((self.trans_dim,))
        self.ratio = config.ratio
        if self.type == 'full':
            self.text_proj = nn.Linear(self.trans_dim, TextEncoder(config).embed_dim)
            self.img_proj = nn.Linear(self.trans_dim, ImageEncoder(config).output_dim)
        elif self.type == 'text':
            self.text_proj = nn.Linear(self.trans_dim, TextEncoder(config).embed_dim)
        elif self.type == 'image':
            self.img_proj = nn.Linear(self.trans_dim, ImageEncoder(config).output_dim)
        else:
            raise NotImplementedError

        self.build_loss_func()

        # MindSpore parameters are initialized automatically

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.shape[0])
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path, log=True):
        ckpt = ms.load_checkpoint(bert_ckpt_path)
        base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

        for k in list(base_ckpt.keys()):
            if k.startswith('MAE_encoder'):
                base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                del base_ckpt[k]
            elif k.startswith('base_model'):
                base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                del base_ckpt[k]

        incompatible = self.load_state_dict(base_ckpt, strict=False)
        if log:
            if incompatible.missing_keys:
                print_log('missing_keys', logger='Transformer')
                print_log(
                    get_missing_parameters_message(incompatible.missing_keys),
                    logger='Transformer'
                )
            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Transformer')
                print_log(
                    get_unexpected_parameters_message(incompatible.unexpected_keys),
                    logger='Transformer'
                )

            print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')

    def _init_weights(self, m):
        # MindSpore中参数初始化已在各层中完成
        pass

    def construct(self, pts):

        neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N

        cls_token = ops.Tile()(self.cls_token, (group_input_tokens.shape[0], 1, 1))
        cls_pos = ops.Tile()(self.cls_pos, (group_input_tokens.shape[0], 1, 1))
        img_token = ops.Tile()(self.img_token, (group_input_tokens.shape[0], 1, 1))
        img_pos = ops.Tile()(self.img_pos, (group_input_tokens.shape[0], 1, 1))
        text_token = ops.Tile()(self.text_token, (group_input_tokens.shape[0], 1, 1))
        text_pos = ops.Tile()(self.text_pos, (group_input_tokens.shape[0], 1, 1))

        pos = self.pos_embed(center)

        x = ops.Concat(axis=1)((cls_token, img_token, text_token, group_input_tokens))

        pos = ops.Concat(axis=1)((cls_pos, img_pos, text_pos, pos))
        # transformer
        x = self.blocks(x, pos)
        x = self.norm(x)
        if self.type == 'text':
            feature = self.text_proj(x[:, 2])
        elif self.type == 'image':
            feature = self.img_proj(x[:, 1])
        else:
            text_feature = self.text_proj(x[:, 2])
            img_feature = self.img_proj(x[:, 1])
            feature = self.ratio * text_feature + img_feature
        return feature


# svm model
@MODELS.register_module()
class PointTransformerSVM(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.num_heads = config.num_heads

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.encoder_dims = config.encoder_dims

        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        self.encoder = Encoder(encoder_channel=self.encoder_dims)

        self.cls_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.cls_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.img_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.text_token = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.img_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))
        self.text_pos = nn.Parameter(ops.Zeros()((1, 1, self.trans_dim), ms.float32))

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        # 使用numpy替代LinSpace以避免Ascend设备兼容性问题
        dpr = np.linspace(0, self.drop_path_rate, self.depth).tolist()
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
            finetune=True,
        )

        self.norm = nn.LayerNorm((self.trans_dim,))

        self.build_loss_func()

        # MindSpore parameters are initialized automatically

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.shape[0])
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path, log=True):
        ckpt = ms.load_checkpoint(bert_ckpt_path)
        base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

        for k in list(base_ckpt.keys()):
            if k.startswith('MAE_encoder'):
                base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                del base_ckpt[k]
            elif k.startswith('base_model'):
                base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                del base_ckpt[k]

        incompatible = self.load_state_dict(base_ckpt, strict=False)
        if log:
            if incompatible.missing_keys:
                print_log('missing_keys', logger='Transformer')
                print_log(
                    get_missing_parameters_message(incompatible.missing_keys),
                    logger='Transformer'
                )
            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Transformer')
                print_log(
                    get_unexpected_parameters_message(incompatible.unexpected_keys),
                    logger='Transformer'
                )

            print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')

    def _init_weights(self, m):
        # MindSpore parameters are initialized automatically
        pass

    def construct(self, pts):

        neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G N

        cls_token = ops.Tile()(self.cls_token, (group_input_tokens.shape[0], 1, 1))
        cls_pos = ops.Tile()(self.cls_pos, (group_input_tokens.shape[0], 1, 1))
        img_token = ops.Tile()(self.img_token, (group_input_tokens.shape[0], 1, 1))
        img_pos = ops.Tile()(self.img_pos, (group_input_tokens.shape[0], 1, 1))
        text_token = ops.Tile()(self.text_token, (group_input_tokens.shape[0], 1, 1))
        text_pos = ops.Tile()(self.text_pos, (group_input_tokens.shape[0], 1, 1))

        pos = self.pos_embed(center)

        x = ops.Concat(axis=1)((cls_token, img_token, text_token, group_input_tokens))
        pos = ops.Concat(axis=1)((cls_pos, img_pos, text_pos, pos))
        # transformer
        x = self.blocks(x, pos)
        x = self.norm(x)
        # 确保x有足够的token用于索引
        if x.shape[1] < 3:
            print(f"[WARNING] x shape {x.shape} has fewer than 3 tokens, padding with zeros")
            # 如果token数量不足，用零填充
            padding = ops.Zeros()((x.shape[0], 3 - x.shape[1], x.shape[2]), x.dtype)
            x = ops.Concat(axis=1)((x, padding))
        
        feature = ops.Concat(axis=-1)([ops.ReduceMax(keep_dims=False)(x[:, :3], 1)[0], ops.ReduceMax(keep_dims=False)(x[:, 3:], 1)[0] + ops.ReduceMean(keep_dims=False)(x[:, 3:], 1)])
        return feature
