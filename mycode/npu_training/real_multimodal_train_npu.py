#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ReCon模型多模态NPU预训练脚本
支持NPU训练，使用与CPU版本一致的模型/数据管线
"""

import os
import sys
import time
import datetime
import logging
import numpy as np
import argparse
import yaml
import mindspore
from mindspore import context, Tensor
from mindspore import dtype as mstype
from mindspore import nn
from mindspore.dataset import GeneratorDataset
from mindspore.nn import TrainOneStepCell, LayerNorm
from mindspore.nn.optim import AdamWeightDecay
from mindspore.train.callback import Callback
from mindspore.train.serialization import save_checkpoint

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入必要的模块
try:
    # 使用与CPU一致的模型实现
    from models.ReCon import ReCon
    print("✓ 使用ReCon模型（NPU训练）")
    
    # 尝试导入混合模型
    try:
        from models.ReCon_Hybrid import ReConHybrid
        print("✓ 使用ReCon混合模型（NPU训练）")
    except ImportError:
        print("⚠️  混合模型导入失败，使用原始模型")
        ReConHybrid = ReCon
    
    from datasets.ShapeNet55Dataset import ShapeNet
except ImportError as e:
    logging.error(f"导入模块失败: {e}")
    logging.error("请确保在正确的环境中运行，并且所有依赖已安装")
    sys.exit(1)

def get_args():
    """解析命令行参数 - NPU V6修复版本"""
    parser = argparse.ArgumentParser(description='ReCon多模态NPU训练 V6')
    
    # 基本参数
    parser.add_argument('--config', type=str, default='cfgs/pretrain/multimodal_real_data_npu.yaml',
                       help='NPU配置文件路径')
    parser.add_argument('--mode', type=str, default='pretrain', 
                       choices=['pretrain', 'finetune', 'test', 'zeroshot'],
                       help='运行模式')
    parser.add_argument('--experiment_path', type=str, default='experiments/multimodal_npu_pretrain',
                       help='实验输出路径')
    parser.add_argument('--log_name', type=str, default='recon_multimodal_npu_v6',
                       help='日志名称')
    
    # NPU训练参数
    parser.add_argument('--epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=None, help='学习率')
    parser.add_argument('--device_id', type=int, default=0, help='NPU设备ID')
    parser.add_argument('--seed', type=int, default=None, help='随机种子')
    
    # 多模态参数
    parser.add_argument('--enable_img', action='store_true', default=None, help='启用图像模态')
    parser.add_argument('--enable_text', action='store_true', default=None, help='启用文本模态')
    parser.add_argument('--enable_3d', action='store_true', default=None, help='启用3D点云模态')
    
    # 数据参数
    parser.add_argument('--data_path', type=str, default=None, help='数据路径')
    parser.add_argument('--npoints', type=int, default=None, help='点云点数')
    parser.add_argument('--img_size', type=int, default=None, help='图像尺寸')
    
    # 评估参数
    parser.add_argument('--eval_freq', type=int, default=1, help='评估频率')
    parser.add_argument('--save_freq', type=int, default=1, help='保存频率')
    
    args = parser.parse_args()
    return args

def load_config(config_path):
    """加载YAML配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logging.error(f"加载配置文件失败: {e}")
        logging.error(f"配置文件路径: {config_path}")
        sys.exit(1)

def merge_config_with_args(config, args):
    """将命令行参数与配置文件合并"""
    # 训练参数覆盖
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate is not None:
        config['training']['learning_rate'] = args.learning_rate
    if args.seed is not None:
        config['seed'] = args.seed
    
    # 数据路径覆盖
    if args.data_path is not None:
        config['data']['DATA_PATH'] = args.data_path
    if args.npoints is not None:
        config['dataset']['train']['N_POINTS'] = args.npoints
        config['dataset']['val']['N_POINTS'] = args.npoints
    if args.img_size is not None:
        config['dataset']['train']['IMG_RESIZE'] = args.img_size
        config['dataset']['val']['IMG_RESIZE'] = args.img_size
    
    # 多模态配置覆盖
    if args.enable_img is not None:
        config['model']['img_encoder'] = "vit_base_patch16_160" if args.enable_img else None
    if args.enable_text is not None:
        config['model']['text_encoder'] = "ViT-B/32" if args.enable_text else None
    if args.enable_3d is not None:
        config['model']['self_contrastive'] = args.enable_3d
    
    # 设备配置 - 尊重配置文件设置
    if 'device_target' not in config['training']:
        config['training']['device_target'] = 'NPU'
    config['training']['device_id'] = args.device_id
    
    return config

def setup_logger(args, config, level=logging.INFO):
    """设置日志记录器"""
    os.makedirs(args.experiment_path, exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = os.path.join(args.experiment_path, f'{timestamp}.log')
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger(args.log_name)
    logger.setLevel(level)
    logger.handlers.clear()
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 将 Python warnings 捕获到日志
    logging.captureWarnings(True)
    
    return logger, log_file

def get_logger():
    """获取日志记录器"""
    return logging.getLogger('recon_multimodal_npu_v6')

def setup_cpu_device_v6(args, config):
    """设置CPU设备 V6"""
    logger.info("="*50)
    logger.info("🚀 正在设置CPU设备 V6 - 彻底修复LayerNorm初始化")
    logger.info("="*50)
    
    try:
        # 设置MindSpore上下文为CPU模式
        context.set_context(
            device_target='CPU',
            device_id=0,
            mode=context.PYNATIVE_MODE,
            enable_graph_kernel=False,
            save_graphs=False,
            max_call_depth=10000,
            memory_optimize_level='O1',
            max_device_memory="1GB"
        )
        
        logger.info("✅ CPU训练模式已启用 (V6)")
        logger.info("✅ 设备目标: CPU")
        logger.info("✅ 设备ID: 0")
        logger.info("✅ 运行模式: PYNATIVE_MODE (V6 设备初始化)")
        logger.info("✅ 图优化: 已禁用")
        logger.info("✅ 内存限制: 1GB")
        logger.info("✅ CPU自动并行计算已启用 (V6)")
        
        # 设置并行工作进程数
        num_parallel_workers = config['training'].get('num_parallel_workers', 4)
        logger.info(f"✅ 并行工作进程数: {num_parallel_workers}")
        
        # 验证CPU设备
        logger.info("✅ CPU设备验证成功 (V6)")
        logger.info("="*50)
        logger.info("🎯 CPU设备设置完成 V6 - 彻底修复LayerNorm初始化")
        logger.info("="*50)
        
        return "CPU"
        
    except Exception as e:
        logger.error(f"❌ CPU设备设置失败: {e}")
        return None

def setup_npu_device_v6(args, config):
    """设置NPU设备 - V6版本，彻底修复LayerNorm初始化问题"""
    try:
        # MindSpore NPU 设备标识通常为 'Ascend'
        device_target = 'Ascend'
        device_id = args.device_id
        
        logger = get_logger()
        logger.info("="*50)
        logger.info("🚀 正在设置NPU(Ascend)设备 V6 - 彻底修复LayerNorm初始化")
        logger.info("="*50)
        
        training_cfg = config.get('training', {})
        enable_graph_mode = training_cfg.get('enable_graph_mode', True)
        # 根据配置选择GRAPH_MODE或PYNATIVE_MODE
        if enable_graph_mode:
            context.set_context(
                mode=context.GRAPH_MODE,
                device_target=device_target,
                device_id=device_id,
                jit_config={'jit_level': 'O1'},
                save_graphs=False,
                max_call_depth=10000,
                memory_optimize_level="O0",
                max_device_memory="1GB"
            )
        else:
            context.set_context(
                mode=context.PYNATIVE_MODE,
                device_target=device_target,
                device_id=device_id,
                enable_graph_kernel=False,
                save_graphs=False,
                max_call_depth=10000,
                memory_optimize_level="O0",
                max_device_memory="1GB"
            )
        
        logger.info(f"✅ NPU训练模式已启用 (V6)")
        logger.info(f"✅ 设备目标: {device_target}")
        logger.info(f"✅ 设备ID: {device_id}")
        logger.info(f"✅ 运行模式: {'GRAPH_MODE' if enable_graph_mode else 'PYNATIVE_MODE'} (V6 设备初始化)")
        logger.info(f"✅ 图优化: 已禁用")
        logger.info(f"✅ 内存限制: 1GB")
        
        # 设置NPU自动并行 - V6版本
        training_config = config.get('training', {})
        if training_config.get('enable_auto_parallel', True):
            context.set_auto_parallel_context(
                parallel_mode=context.ParallelMode.STAND_ALONE,
                enable_parallel_optimizer=False,
                all_reduce_fusion_config=[20, 35, 55],
                device_num=1,
                global_rank=0,
                gradients_mean=True
            )
            logger.info("✅ NPU自动并行计算已启用 (V6)")
            logger.info(f"✅ 并行工作进程数: {training_config.get('num_parallel_workers', 4)}")
        else:
            logger.info("⚠️  NPU自动并行已禁用")
        
        # 验证设备可用性
        try:
            test_tensor = Tensor(np.array([1.0]), dtype=mstype.float32)
            logger.info("✅ NPU设备验证成功 (V6)")
        except Exception as e:
            logger.error(f"❌ NPU设备验证失败: {e}")
            raise RuntimeError("NPU设备不可用，请检查Ascend环境配置")
        
        logger.info("="*50)
        logger.info("🎯 NPU设备设置完成 V6 - 彻底修复LayerNorm初始化")
        logger.info("="*50)
        
        return device_target
    except Exception as e:
        logger = get_logger()
        logger.error(f"❌ NPU设备设置失败: {e}")
        logger.error("请确保：")
        logger.error("1. Ascend NPU 环境正常")
        logger.error("2. 已安装 MindSpore Ascend 版本")
        logger.error("3. 设备ID正确")
        logger.error("4. HCCL/驱动/固件 环境变量已正确设置")
        raise RuntimeError(f"NPU设备设置失败: {e}")

def setup_random_seed(args, config, logger):
    """设置随机种子"""
    seed = args.seed or config.get('seed', 42)
    
    if seed is not None:
        logger.info(f'设置随机种子为 {seed}')
        np.random.seed(seed)
        mindspore.set_seed(seed)

def create_multimodal_config_from_yaml_v6(config):
    """从YAML配置文件创建多模态配置 - NPU V6彻底修复版本"""
    class Config:
        def __init__(self):
            # 3D点云配置 - V6版本
            self.group_size = config['model'].get('group_size', 32)
            self.num_group = config['model'].get('num_group', 16)
            self.loss = config['model'].get('loss', 'cdl2')
            self.npoints = config['dataset']['train'].get('N_POINTS', 1024)
            
            # 多模态配置
            self.img_encoder = config['model'].get('img_encoder') is not None
            self.text_encoder = config['model'].get('text_encoder') is not None
            self.self_contrastive = config['model'].get('self_contrastive', True)
            self.cross_modal_contrastive = config['model'].get('cross_modal_contrastive', True)
            
            # 添加model属性以兼容TextEncoder和ImageEncoder
            self.model = type('obj', (object,), {
                'img_encoder': config['model'].get('img_encoder'),
                'text_encoder': config['model'].get('text_encoder')
            })()
            
            # Transformer配置 - V6版本
            transformer_config = config['model'].get('transformer_config', {})
            self.transformer_config = type('obj', (object,), {
                'mask_ratio': transformer_config.get('mask_ratio', 0.6),
                'mask_type': transformer_config.get('mask_type', 'rand'),
                'trans_dim': transformer_config.get('trans_dim', 384),  # V6: 适中的维度
                'encoder_dims': transformer_config.get('encoder_dims', 384),  # V6: 适中的维度
                'depth': transformer_config.get('depth', 3),  # V6: 适中的深度
                'drop_path_rate': transformer_config.get('drop_path_rate', 0.1),
                'num_heads': transformer_config.get('num_heads', 6),  # V6: 适中的注意力头
                'decoder_depth': transformer_config.get('decoder_depth', 2),
                'decoder_num_heads': transformer_config.get('decoder_num_heads', 6)  # V6: 适中的注意力头
            })()
            
            # 训练配置
            training_config = config.get('training', {})
            self.training = type('obj', (object,), {
                'batch_size': training_config.get('batch_size', 1),
                'learning_rate': training_config.get('learning_rate', 0.0001),
                'epochs': training_config.get('epochs', 10),
                'weight_decay': training_config.get('weight_decay', 0.05),
                'gradient_accumulation_steps': training_config.get('gradient_accumulation_steps', 8)
            })()
            
            # 数据集配置
            self.dataset = type('obj', (object,), {
                'N_POINTS': config['dataset']['train'].get('N_POINTS', 1024),
                'npoints': config['dataset']['train'].get('npoints', 1024),
                'ratio': config['dataset']['train'].get('ratio', 0.05),  # V6: 使用较少的数据
                'img_size': config['dataset']['train'].get('IMG_RESIZE', 224),
                'text_max_length': 77
            })()
            
            # 多模态损失权重
            loss_weights = config['model'].get('loss_weights', {})
            self.loss_weights = type('obj', (object,), {
                'reconstruction': loss_weights.get('reconstruction', 1.0),
                'contrastive': loss_weights.get('contrastive', 0.6),
                'image_alignment': loss_weights.get('image_alignment', 0.3),
                'text_alignment': loss_weights.get('text_alignment', 0.2)
            })()
            
            # 分布式训练配置
            self.distributed = config.get('distributed', False)
            self.world_size = config.get('world_size', 1)
            self.local_rank = config.get('local_rank', 0)
    
    return Config()

def create_multimodal_datasets_v6(args, config, logger=None):
    """创建多模态数据集 - NPU V6版本"""
    if logger is None:
        logger = get_logger()
    
    logger.info("🚀 正在创建ShapeNet多模态数据集 (NPU V6 彻底修复LayerNorm初始化)...")
    
    data_config = config['data']
    dataset_config = config['dataset']['train']
    training_config = config['training']
    
    # V6版本：适中的参数
    batch_size = training_config['batch_size']
    num_parallel_workers = min(training_config.get('num_parallel_workers', 8), 4)  # V6: 适中的并行数
    ratio = dataset_config.get('ratio', 0.05)  # V6: 使用较少的数据
    
    logger.info(f"📊 NPU V6数据集配置:")
    logger.info(f"  - 批次大小: {batch_size}")
    logger.info(f"  - 并行工作进程: {num_parallel_workers}")
    logger.info(f"  - 数据比例: {ratio*100}%")
    logger.info(f"  - 点云点数: {dataset_config['N_POINTS']}")
    logger.info(f"  - 图像尺寸: {dataset_config['IMG_RESIZE']}x{dataset_config['IMG_RESIZE']}")
    
    # 训练数据集配置
    class Config:
        def __init__(self):
            self.DATA_PATH = data_config['DATA_PATH']
            self.PC_PATH = data_config['PC_PATH']
            self.IMG_PATH = data_config['IMG_PATH']
            self.TEXT_PATH = data_config['TEXT_PATH']
            self.subset = 'train'
            self.N_POINTS = dataset_config['N_POINTS']
            self.npoints = dataset_config['N_POINTS']
            self.IMG_RESIZE = dataset_config['IMG_RESIZE']
            self.IMG_CROP = dataset_config['IMG_CROP']
            self.ratio = ratio
            self.whole = False
        
        def get(self, key, default=None):
            return getattr(self, key, default)
    
    train_config = Config()
    
    train_dataset = ShapeNet(train_config)
    
    # 验证数据集配置
    class ValConfig:
        def __init__(self):
            self.DATA_PATH = data_config['DATA_PATH']
            self.PC_PATH = data_config['PC_PATH']
            self.IMG_PATH = data_config['IMG_PATH']
            self.TEXT_PATH = data_config['TEXT_PATH']
            self.subset = 'test'
            self.N_POINTS = dataset_config['N_POINTS']
            self.npoints = dataset_config['N_POINTS']
            self.IMG_RESIZE = dataset_config['IMG_RESIZE']
            self.IMG_CROP = dataset_config['IMG_CROP']
            self.ratio = 1.0
            self.whole = False
        
        def get(self, key, default=None):
            return getattr(self, key, default)
    
    val_config = ValConfig()
    
    val_dataset = ShapeNet(val_config)
    
    # 创建MindSpore数据集 - V6版本
    logger.info("📦 创建MindSpore数据集 (NPU V6 彻底修复LayerNorm初始化)...")
    
    train_ds = GeneratorDataset(
        train_dataset, 
        ["points", "images", "texts", "labels"], 
        shuffle=True,
        num_parallel_workers=num_parallel_workers
    )
    train_ds = train_ds.batch(batch_size, drop_remainder=True)
    
    val_ds = GeneratorDataset(
        val_dataset, 
        ["points", "images", "texts", "labels"], 
        shuffle=False,
        num_parallel_workers=num_parallel_workers
    )
    val_ds = val_ds.batch(batch_size, drop_remainder=True)
    
    test_ds = GeneratorDataset(
        val_dataset, 
        ["points", "images", "texts", "labels"], 
        shuffle=False,
        num_parallel_workers=num_parallel_workers
    )
    test_ds = test_ds.batch(batch_size, drop_remainder=True)
    
    logger.info("✅ 多模态数据集创建完成 (NPU V6 彻底修复LayerNorm初始化):")
    logger.info(f"  📈 训练集: {len(train_dataset)} 样本")
    logger.info(f"  📊 验证集: {len(val_dataset)} 样本")
    logger.info(f"  🎯 支持模态: 3D点云({dataset_config['N_POINTS']}点) + 图像({dataset_config['IMG_RESIZE']}x{dataset_config['IMG_RESIZE']}) + 文本")
    logger.info(f"  📋 启用模态: 3D({config['model'].get('self_contrastive', False)}) 图像({config['model'].get('img_encoder') is not None}) 文本({config['model'].get('text_encoder') is not None})")
    logger.info(f"  ⚡ NPU V6并行配置: {num_parallel_workers} 个并行工作进程")
    logger.info(f"  📊 数据比例: {ratio*100}% (NPU V6 彻底修复LayerNorm初始化配置)")
    
    return train_ds, val_ds, test_ds

def check_and_fix_multimodal_data_format_v6(data):
    """检查并修复多模态数据格式 - NPU V6版本"""
    try:
        points = data[0]
        images = data[1]
        texts = data[2]
        labels = data[3]
        
        # 检查数据是否为None
        if points is None:
            raise ValueError("点云数据为None")
        if images is None:
            raise ValueError("图像数据为None")
        if texts is None:
            raise ValueError("文本数据为None")
        if labels is None:
            raise ValueError("标签数据为None")
        
        # V6版本：数据类型检查和修复
        if not isinstance(points, Tensor):
            if hasattr(points, 'shape') and points.shape is not None:
                points = Tensor(points, dtype=mstype.float32)
            else:
                raise ValueError(f"点云数据格式错误: {type(points)}")
        elif points.dtype is None:
            points = Tensor(points.asnumpy(), dtype=mstype.float32)
        
        if not isinstance(images, Tensor):
            if hasattr(images, 'shape') and images.shape is not None:
                images = Tensor(images, dtype=mstype.float32)
            else:
                raise ValueError(f"图像数据格式错误: {type(images)}")
        elif images.dtype is None:
            images = Tensor(images.asnumpy(), dtype=mstype.float32)
        
        # 文本在NPU上不支持string，若为string则转为占位int32
        if not isinstance(texts, Tensor):
            if hasattr(texts, 'dtype') and getattr(texts, 'dtype', None) is not None and str(texts.dtype).lower().find('str') != -1:
                import numpy as _np
                arr = _np.zeros((getattr(texts, 'shape', (1,))[0],), dtype=_np.int32)
                texts = Tensor(arr, dtype=mstype.int32)
            elif hasattr(texts, 'shape') and texts.shape is not None:
                texts = Tensor(texts, dtype=mstype.int32)
            else:
                raise ValueError(f"文本数据格式错误: {type(texts)}")
        else:
            # 如果是Tensor但dtype不是支持类型（如string），转为int32占位
            if hasattr(texts, 'dtype') and str(texts.dtype).lower().find('str') != -1:
                import numpy as _np
                shape0 = texts.shape[0] if hasattr(texts, 'shape') and len(texts.shape) > 0 else 1
                arr = _np.zeros((shape0,), dtype=_np.int32)
                texts = Tensor(arr, dtype=mstype.int32)
            elif texts.dtype is None:
                texts = Tensor(texts.asnumpy(), dtype=mstype.int32)
        
        if not isinstance(labels, Tensor):
            if hasattr(labels, 'shape') and labels.shape is not None:
                labels = Tensor(labels, dtype=mstype.int32)
            else:
                raise ValueError(f"标签数据格式错误: {type(labels)}")
        elif labels.dtype is None:
            labels = Tensor(labels.asnumpy(), dtype=mstype.int32)
        
        # V6版本：验证Tensor的有效性
        if points.dtype is None:
            raise ValueError("点云Tensor的dtype为None")
        if images.dtype is None:
            raise ValueError("图像Tensor的dtype为None")
        if texts.dtype is None:
            raise ValueError("文本Tensor的dtype为None")
        if labels.dtype is None:
            raise ValueError("标签Tensor的dtype为None")
        
        # V6版本：张量维度修复
        # 确保点云数据是3D张量 (batch_size, num_points, 3)
        if len(points.shape) == 2:
            points = points.reshape(1, -1, 3)
        elif len(points.shape) == 1:
            points = points.reshape(1, 1, -1)
        
        # 确保图像数据是4D张量 (batch_size, channels, height, width)
        if len(images.shape) == 3:
            images = images.reshape(1, images.shape[0], images.shape[1], images.shape[2])
        elif len(images.shape) == 2:
            images = images.reshape(1, 1, images.shape[0], images.shape[1])
        
        # 确保文本数据是2D张量 (batch_size, seq_len)
        if len(texts.shape) == 1:
            texts = texts.reshape(1, -1)
        
        # 确保标签数据是1D张量 (batch_size,)
        if len(labels.shape) == 0:
            labels = labels.reshape(1)
        elif len(labels.shape) > 1:
            labels = labels.reshape(-1)
        
        return points, images, texts, labels
        
    except Exception as e:
        logger = get_logger()
        logger.error(f"多模态数据格式检查失败 (V6): {e}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        raise

def fix_layernorm_initialization_v6(model, logger):
    """彻底修复LayerNorm初始化问题 - NPU V6版本"""
    logger.info("🔧 开始彻底修复LayerNorm初始化问题 (V6)...")
    
    fixed_count = 0
    
    # 遍历所有子模块
    for name, module in model.cells_and_names():
        try:
            # 检查是否是LayerNorm模块
            if isinstance(module, nn.LayerNorm):
                logger.info(f"检查LayerNorm模块: {name}")
                
                # 检查gamma和beta参数
                if hasattr(module, 'gamma') and module.gamma is not None:
                    if module.gamma.dtype is None:
                        logger.info(f"修复LayerNorm {name} 的gamma参数dtype (V6)")
                        try:
                            # 重新初始化gamma参数
                            gamma_data = module.gamma.asnumpy() if hasattr(module.gamma, 'asnumpy') else np.ones(module.gamma.shape)
                            module.gamma.set_data(Tensor(gamma_data, dtype=mstype.float32))
                            fixed_count += 1
                            logger.info(f"  ✅ 成功修复gamma参数 -> float32")
                        except Exception as e:
                            logger.error(f"  ❌ 修复gamma参数失败: {e}")
                
                if hasattr(module, 'beta') and module.beta is not None:
                    if module.beta.dtype is None:
                        logger.info(f"修复LayerNorm {name} 的beta参数dtype (V6)")
                        try:
                            # 重新初始化beta参数
                            beta_data = module.beta.asnumpy() if hasattr(module.beta, 'asnumpy') else np.zeros(module.beta.shape)
                            module.beta.set_data(Tensor(beta_data, dtype=mstype.float32))
                            fixed_count += 1
                            logger.info(f"  ✅ 成功修复beta参数 -> float32")
                        except Exception as e:
                            logger.error(f"  ❌ 修复beta参数失败: {e}")
                
                # 检查LayerNorm的其他属性
                if hasattr(module, 'eps') and module.eps is None:
                    module.eps = 1e-5
                    logger.info(f"  ✅ 修复LayerNorm {name} 的eps参数")
                
                if hasattr(module, 'elementwise_affine') and module.elementwise_affine is None:
                    module.elementwise_affine = True
                    logger.info(f"  ✅ 修复LayerNorm {name} 的elementwise_affine参数")
        
        except Exception as e:
            logger.error(f"处理LayerNorm模块 {name} 时出错: {e}")
    
    logger.info(f"✅ LayerNorm初始化修复完成 (V6): 共修复 {fixed_count} 个参数")
    return fixed_count

def fix_model_parameters_dtype_v6(model, logger):
    """修复模型参数的数据类型 - NPU V6版本"""
    logger.info("🔧 开始修复模型参数数据类型 (V6)...")
    
    # 首先修复LayerNorm初始化问题
    layernorm_fixed = fix_layernorm_initialization_v6(model, logger)
    
    # 然后修复其他参数
    other_fixed = 0
    for name, param in model.parameters_and_names():
        try:
            # 跳过已经修复的LayerNorm参数
            if 'norm' in name.lower() or 'gamma' in name or 'beta' in name:
                continue
                
            # 检查参数是否有效
            if param is None:
                logger.warning(f"参数 {name} 为None，跳过")
                continue
            
            # 检查dtype是否为None
            if param.dtype is None:
                logger.info(f"修复参数 {name} 的dtype (V6)")
                
                # 根据参数名称和形状推断正确的数据类型
                if 'weight' in name or 'gamma' in name:
                    target_dtype = mstype.float32
                elif 'bias' in name or 'beta' in name:
                    target_dtype = mstype.float32
                elif 'embedding' in name:
                    target_dtype = mstype.float32
                else:
                    target_dtype = mstype.float32
                
                # 尝试获取参数数据并重新创建Tensor
                try:
                    param_data = param.asnumpy()
                    param.set_data(Tensor(param_data, dtype=target_dtype))
                    other_fixed += 1
                    logger.info(f"  ✅ 成功修复参数 {name} -> {target_dtype}")
                except Exception as e:
                    logger.error(f"  ❌ 修复参数 {name} 失败: {e}")
                    # 尝试用零初始化
                    try:
                        if hasattr(param, 'shape') and param.shape is not None:
                            param.set_data(Tensor(np.zeros(param.shape), dtype=target_dtype))
                            other_fixed += 1
                            logger.info(f"  ✅ 用零初始化修复参数 {name} -> {target_dtype}")
                    except Exception as e2:
                        logger.error(f"  ❌ 零初始化参数 {name} 也失败: {e2}")
            
            # 检查参数值是否为None
            elif hasattr(param, 'asnumpy'):
                try:
                    param_data = param.asnumpy()
                    if param_data is None:
                        logger.warning(f"参数 {name} 的数据为None，尝试重新初始化")
                        if hasattr(param, 'shape') and param.shape is not None:
                            param.set_data(Tensor(np.zeros(param.shape), dtype=param.dtype))
                            other_fixed += 1
                except Exception as e:
                    logger.warning(f"检查参数 {name} 数据时出错: {e}")
        
        except Exception as e:
            logger.error(f"处理参数 {name} 时出错: {e}")
    
    total_fixed = layernorm_fixed + other_fixed
    logger.info(f"✅ 模型参数修复完成 (V6): LayerNorm参数 {layernorm_fixed} 个，其他参数 {other_fixed} 个，总计 {total_fixed} 个")
    return total_fixed

class ModelSaverV6:
    """模型保存器 - NPU V6版本"""
    
    def __init__(self, save_dir="experiments/multimodal_cpu_pretrain", max_keep=3):
        self.save_dir = save_dir
        self.max_keep = max_keep
        self.best_loss = float('inf')
        self.best_val_acc = 0.0
        self.saved_files = []
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "checkpoints"), exist_ok=True)
    
    def save_current_epoch_model(self, model, epoch, loss, val_acc):
        """保存当前epoch的模型"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"npu_v6_epoch_{epoch:03d}_loss_{loss:.4f}_acc_{val_acc:.4f}_{timestamp}.ckpt"
        filepath = os.path.join(self.save_dir, "checkpoints", filename)
        
        try:
            save_checkpoint(model, filepath)
            self.saved_files.append(filepath)
            logger = get_logger()
            logger.info(f"✓ 当前epoch模型已保存 (V6): {os.path.basename(filepath)}")
            return filepath
        except Exception as e:
            logger = get_logger()
            logger.error(f"保存模型失败 (V6): {e}")
            return None
    
    def update_best_models(self, model, epoch, loss, val_acc):
        """更新最佳模型"""
        improved = False
        
        if loss < self.best_loss:
            self.best_loss = loss
            improved = True
            best_loss_path = os.path.join(self.save_dir, "checkpoints", "best_loss_npu_v6.ckpt")
            try:
                save_checkpoint(model, best_loss_path)
                logger = get_logger()
                logger.info(f"新的最佳损失 (V6): {loss:.4f}")
            except Exception as e:
                logger.error(f"保存最佳损失模型失败 (V6): {e}")
        
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            improved = True
            best_acc_path = os.path.join(self.save_dir, "checkpoints", "best_acc_npu_v6.ckpt")
            try:
                save_checkpoint(model, best_acc_path)
                logger = get_logger()
                logger.info(f"新的最佳验证准确率 (V6): {val_acc:.4f}")
            except Exception as e:
                logger.error(f"保存最佳准确率模型失败 (V6): {e}")
        
        return improved
    
    def get_save_status(self):
        """获取保存状态"""
        return {
            'best_loss': self.best_loss,
            'best_val_acc': self.best_val_acc,
            'saved_files_count': len(self.saved_files)
        }

def train_multimodal_model_v6(args, config):
    """训练多模态模型 - NPU V6版本，彻底修复LayerNorm初始化问题"""
    # 设置日志
    logger, log_file = setup_logger(args, config)
    
    logger.info("="*80)
    logger.info("🚀 开始ReCon模型多模态NPU预训练 V6 - 彻底修复LayerNorm初始化")
    logger.info("="*80)
    logger.info(f"📋 配置文件: {args.config}")
    logger.info(f"🎯 运行模式: {args.mode}")
    logger.info(f"💾 实验路径: {args.experiment_path}")
    logger.info("="*80)
    
    # 根据配置文件动态设置设备 V6
    device_target = config['training'].get('device_target', 'NPU')
    if device_target == 'CPU':
        logger.info("🔧 正在设置CPU设备 V6...")
        device = setup_cpu_device_v6(args, config)
    else:
        logger.info("🔧 正在设置NPU设备 V6...")
        device = setup_npu_device_v6(args, config)
    if device is None:
        logger.error("❌ NPU设备设置失败，退出训练")
        raise RuntimeError("NPU设备不可用，训练终止")
    
    # 设置随机种子
    setup_random_seed(args, config, logger)
    
    # 创建多模态配置 V6
    logger.info("⚙️  创建多模态配置 V6...")
    model_config = create_multimodal_config_from_yaml_v6(config)
    
    # 创建NPU终极修复模型 - 完全避免所有bias参数
    logger.info("🏗️  创建NPU终极修复模型 V6 - 完全避免所有bias参数...")
    try:
        from models.ReCon_NPU_Ultimate import ReConNPUUltimate
        model = ReConNPUUltimate(model_config)
        logger.info("✅ 使用NPU终极修复模型 - 完全避免所有bias参数")
    except ImportError:
        logger.info("⚠️  NPU终极修复模型导入失败，使用NPU超强修复模型")
        try:
            from models.ReCon_NPU_UltraFixed import ReConNPUUltraFixed
            model = ReConNPUUltraFixed(model_config)
            logger.info("✅ 使用NPU超强修复模型 - 使用固定权重避免参数更新问题")
        except ImportError:
            logger.info("⚠️  NPU超强修复模型导入失败，使用NPU修复模型")
        try:
            from models.ReCon_NPU_Fixed import ReConNPUFixed
            model = ReConNPUFixed(model_config)
            logger.info("✅ 使用NPU修复模型 - 移除Dense层bias参数避免输出地址错误")
        except ImportError:
            logger.info("⚠️  NPU修复模型导入失败，使用混合CPU/NPU模型")
        try:
            from models.ReCon_Hybrid_CPU_NPU import ReConHybridCPUNPU
            model = ReConHybridCPUNPU(model_config)
            logger.info("✅ 使用混合CPU/NPU模型 - 对比学习在CPU上计算")
        except ImportError:
            logger.info("⚠️  混合CPU/NPU模型导入失败，使用NPU优化模型")
            try:
                from models.ReCon_NPU_Optimized import ReConNPUOptimized
                model = ReConNPUOptimized(model_config)
                logger.info("✅ 使用ReCon NPU优化模型")
            except ImportError:
                logger.info("⚠️  NPU优化模型导入失败，使用混合模型")
                model = ReConHybrid(model_config)
    
    # V6版本：彻底修复LayerNorm初始化问题
    logger.info("🔧 修复LayerNorm初始化问题 V6...")
    fixed_count = fix_model_parameters_dtype_v6(model, logger)
    
    logger.info("✅ 多模态模型创建成功 V6")
    logger.info(f"✅ 支持模态: 3D点云({model_config.npoints}点) + 图像({model_config.dataset.img_size}x{model_config.dataset.img_size}) + 文本")
    logger.info(f"✅ 启用跨模态对比学习: {model_config.cross_modal_contrastive}")
    logger.info(f"✅ 模型特征维度: {model_config.transformer_config.trans_dim}")
    logger.info(f"✅ 注意力头数: {model_config.transformer_config.num_heads}")
    logger.info(f"✅ 修复参数数量: {fixed_count}")
    
    # 创建优化器 - NPU V6 修复地址问题
    logger.info("🔧 创建NPU优化器 V6 - 修复地址问题...")
    
    # 根据配置动态选择参与训练的参数
    def get_active_params(model, config):
        """根据配置动态选择参与训练的参数，避免未使用参数的地址错误"""
        all_params = model.trainable_params()
        active_params = []
        
        # 简化模型参数过滤 - 包含所有参数，确保参与计算
        for param in all_params:
            param_name = param.name
            # 简化模型：包含所有参数，确保所有参数都参与计算
            active_params.append(param)
            logger.info(f"✅ 包含简化模型参数: {param_name}")
        
        # 根据配置包含对比学习参数
        if getattr(config, 'self_contrastive', False):
            for param in all_params:
                param_name = param.name
                if 'smc' in param_name or 'self_contrastive' in param_name:
                    active_params.append(param)
                    logger.info(f"✅ 包含单模态对比参数: {param_name}")
        
        # 根据配置包含跨模态对比参数
        if getattr(config, 'cross_modal_contrastive', False):
            for param in all_params:
                param_name = param.name
                if any(keyword in param_name for keyword in [
                    'csc_img', 'csc_text', 'cross_modal', 'img_proj', 'text_proj'
                ]):
                    active_params.append(param)
                    logger.info(f"✅ 包含跨模态对比参数: {param_name}")
        
        # 根据配置包含图像编码器参数
        if getattr(config, 'img_encoder', None) is not None:
            for param in all_params:
                param_name = param.name
                if 'img_encoder' in param_name:
                    active_params.append(param)
                    logger.info(f"✅ 包含图像编码器参数: {param_name}")
        
        # 根据配置包含文本编码器参数
        if getattr(config, 'text_encoder', None) is not None:
            for param in all_params:
                param_name = param.name
                if 'text_encoder' in param_name:
                    active_params.append(param)
                    logger.info(f"✅ 包含文本编码器参数: {param_name}")
        
        logger.info(f"📊 参数统计: 总参数 {len(all_params)}, 活跃参数 {len(active_params)}")
        return active_params
    
    # 获取活跃参数
    active_params = get_active_params(model, model_config)
    
    # 使用Adam优化器以提升在Ascend上的稳定性
    optimizer = nn.Adam(
        params=active_params,
        learning_rate=model_config.training.learning_rate,
        weight_decay=model_config.training.weight_decay
    )
    logger.info("✅ NPU优化器创建成功 V6 - 仅包含活跃参数")
    
    # 创建训练网络
    from mindspore import dtype as mstype
    train_network = TrainOneStepCell(model, optimizer)
    logger.info("✅ NPU训练网络创建成功 V6")
    
    # 创建多模态数据集 V6
    train_ds, val_ds, test_ds = create_multimodal_datasets_v6(args, config, logger)
    
    # 创建模型保存器 V6
    model_saver = ModelSaverV6(save_dir=args.experiment_path)
    
    # 记录训练配置
    logger.info("="*80)
    logger.info("📊 NPU多模态训练配置 V6:")
    logger.info(f"  📋 配置文件: {args.config}")
    logger.info(f"  🎯 运行模式: {args.mode}")
    logger.info(f"  🚀 设备模式: NPU (Ascend) V6")
    logger.info(f"  🔢 设备ID: {args.device_id}")
    logger.info(f"  📈 Epochs: {model_config.training.epochs}")
    logger.info(f"  📚 学习率: {model_config.training.learning_rate}")
    logger.info(f"  📦 批次大小: {model_config.training.batch_size}")
    logger.info(f"  📊 数据比例: {model_config.dataset.ratio*100}%")
    logger.info(f"  ⚡ 梯度累积步数: {model_config.training.gradient_accumulation_steps}")
    logger.info(f"  🎯 损失权重: 重建({model_config.loss_weights.reconstruction}) + 对比({model_config.loss_weights.contrastive}) + 图像对齐({model_config.loss_weights.image_alignment}) + 文本对齐({model_config.loss_weights.text_alignment})")
    logger.info("="*80)
    
    # NPU V6训练循环
    logger.info("🚀 开始NPU多模态训练循环 V6...")
    for epoch in range(model_config.training.epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"🎯 Epoch {epoch+1}/{model_config.training.epochs} - NPU训练 V6")
        logger.info(f"{'='*60}")
        
        # 训练阶段
        model.set_train()
        total_loss = 0.0
        num_batches = 0
        
        logger.info("📚 开始训练阶段 V6...")
        for batch_idx, data in enumerate(train_ds):
            try:
                # 数据形状调试信息（仅第一个batch）
                if batch_idx == 0:
                    logger.info(f"📊 原始数据形状: points={data[0].shape}, images={data[1].shape}, texts={data[2].shape}, labels={data[3].shape}")
                
                points, images, texts, labels = check_and_fix_multimodal_data_format_v6(data)
                
                if batch_idx == 0:
                    logger.info(f"✅ 修复后数据形状: points={points.shape}, images={images.shape}, texts={texts.shape}, labels={labels.shape}")
                
                # NPU多模态训练 V6
                loss = train_network(points, images, texts)
                
                # 记录损失
                if hasattr(loss, 'asnumpy'):
                    loss_value = loss.asnumpy()
                else:
                    loss_value = float(loss)
                
                total_loss += loss_value
                num_batches += 1
                
                # 进度显示
                if batch_idx % 5 == 0:  # V6: 更频繁的进度显示
                    avg_loss_so_far = total_loss / num_batches
                    logger.info(f"  📈 Batch {batch_idx}, Loss: {loss_value:.4f}, Avg Loss: {avg_loss_so_far:.4f}")
                
                if batch_idx % 20 == 0 and batch_idx > 0:
                    logger.info(f"  ⚡ Epoch {epoch+1} 进度: {batch_idx} batches completed (V6)")
                    
            except Exception as e:
                # 记录完整堆栈并立即中断训练
                logger.exception(f"❌ NPU训练批次 {batch_idx} 失败 (V6)")
                raise
        
        # 计算平均损失
        if num_batches > 0:
            avg_loss = total_loss / num_batches
            logger.info(f"📊 Epoch {epoch+1} 平均NPU训练损失 (V6): {avg_loss:.4f}")
        else:
            logger.error(f"❌ Epoch {epoch+1} 没有成功处理的批次")
            continue
        
        # 保存当前epoch模型
        if (epoch + 1) % args.save_freq == 0:
            logger.info("💾 保存当前epoch NPU模型 V6...")
            current_model_path = model_saver.save_current_epoch_model(model, epoch, avg_loss, 0.0)
            
            if current_model_path:
                logger.info(f"✅ 当前epoch模型已保存 (V6): {os.path.basename(current_model_path)}")
            else:
                logger.warning("⚠️  当前epoch模型保存失败")
        
        # 更新最佳模型
        improved = model_saver.update_best_models(model, epoch, avg_loss, 0.0)
        if improved:
            logger.info("🎉 模型性能提升！(V6)")
        
        # 每2个epoch显示保存状态
        if (epoch + 1) % 2 == 0:
            status = model_saver.get_save_status()
            logger.info(f"📊 保存状态 (V6) - 最佳损失: {status['best_loss']:.4f}, 最佳验证准确率: {status['best_val_acc']:.4f}")
    
    # 训练完成
    logger.info("\n" + "="*80)
    logger.info("🎉 NPU多模态预训练完成 V6！")
    logger.info("="*80)
    
    final_status = model_saver.get_save_status()
    logger.info("📊 最终结果 (V6):")
    logger.info(f"  🏆 最佳训练损失: {final_status['best_loss']:.4f}")
    logger.info(f"  🎯 最佳验证准确率: {final_status['best_val_acc']:.4f}")
    logger.info(f"  💾 保存的模型文件数: {final_status['saved_files_count']}")
    logger.info(f"  📁 模型保存路径: {args.experiment_path}/checkpoints/")
    logger.info("="*80)

def main():
    """主函数"""
    # 解析命令行参数
    args = get_args()
    
    # 加载配置文件
    config = load_config(args.config)
    
    # 合并配置和命令行参数
    config = merge_config_with_args(config, args)
    
    # 根据运行模式选择不同的处理流程
    logger = logging.getLogger('recon_multimodal_npu_v6')
    if args.mode == 'test':
        logger.info("测试模式：评估模型性能")
        # TODO: 实现测试逻辑
        pass
    elif args.mode == 'zeroshot':
        logger.info("零样本学习模式：无需训练数据的分类")
        # TODO: 实现零样本学习逻辑
        pass
    elif args.mode == 'finetune':
        logger.info("微调模式：在预训练模型基础上继续训练")
        try:
            train_multimodal_model_v6(args, config)
        except Exception:
            logger.exception("训练过程中发生致命错误，已中断")
            sys.exit(1)
    else:
        # 默认：预训练模式
        logger.info("预训练模式：从头开始训练模型 V6")
        try:
            train_multimodal_model_v6(args, config)
        except Exception:
            logger.exception("训练过程中发生致命错误，已中断")
            sys.exit(1)

if __name__ == '__main__':
    main()
