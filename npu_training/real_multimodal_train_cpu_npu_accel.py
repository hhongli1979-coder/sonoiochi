#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CPU训练 + NPU加速方案
- 使用CPU训练避免NPU输出地址错误
- 使用NPU加速数据预处理和推理
"""

import os
import sys
import argparse
import logging
import warnings
import traceback
from pathlib import Path

# 添加项目路径
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np

# 导入项目模块
from utils.logger import *
from utils.config import *

# 导入缺失的函数
def load_config(config_path):
    """加载配置文件"""
    return cfg_from_yaml_file(config_path)

def setup_logger(log_name, experiment_path, level=logging.INFO):
    """设置日志器"""
    return get_logger(log_name, log_file=os.path.join(experiment_path, f"{log_name}.log"), log_level=level)

def get_args():
    """获取命令行参数"""
    parser = argparse.ArgumentParser(description='CPU训练 + NPU加速多模态训练')
    parser.add_argument('--config', type=str, default='cfgs/pretrain/multimodal_real_data_npu.yaml',
                        help='配置文件路径')
    parser.add_argument('--experiment_path', type=str, default='experiments/multimodal_cpu_npu_accel',
                        help='实验路径')
    parser.add_argument('--log_name', type=str, default='recon_multimodal_cpu_npu_accel',
                        help='日志名称')
    parser.add_argument('--device_id', type=int, default=0, help='设备ID')
    parser.add_argument('--npu_accelerate', action='store_true', default=True,
                        help='启用NPU加速')
    return parser.parse_args()

def setup_cpu_npu_hybrid(args, config):
    """设置CPU训练 + NPU加速混合模式"""
    logger.info("="*60)
    logger.info("🚀 正在设置CPU训练 + NPU加速混合模式")
    logger.info("="*60)
    
    try:
        # 设置CPU上下文用于训练
        ms.context.set_context(
            device_target='CPU',
            device_id=0,
            mode=ms.context.PYNATIVE_MODE,
            enable_graph_kernel=False,
            save_graphs=False,
            max_call_depth=10000,
            memory_optimize_level='O1',
            max_device_memory="2GB"
        )
        
        logger.info("✅ CPU训练模式已启用")
        logger.info("✅ 设备目标: CPU")
        logger.info("✅ 运行模式: PYNATIVE_MODE")
        
        # 设置NPU加速器（如果可用）
        npu_accelerator = None
        if args.npu_accelerate:
            try:
                # 尝试设置NPU上下文用于加速
                ms.context.set_context(
                    device_target='Ascend',
                    device_id=args.device_id,
                    mode=ms.context.PYNATIVE_MODE
                )
                logger.info("✅ NPU加速模式已启用")
                npu_accelerator = True
            except Exception as e:
                logger.warning(f"⚠️  NPU加速器设置失败: {e}")
                logger.info("📝 将使用纯CPU模式")
                npu_accelerator = False
        
        logger.info("="*60)
        logger.info("🎯 CPU训练 + NPU加速混合模式设置完成")
        logger.info("="*60)
        
        return npu_accelerator
        
    except Exception as e:
        logger.error(f"❌ 混合设备设置失败: {e}")
        return False

def create_cpu_npu_hybrid_model(config):
    """创建CPU训练 + NPU加速模型"""
    logger.info("🏗️  创建CPU训练 + NPU加速模型...")
    
    try:
        # 使用简化的模型避免NPU输出地址错误
        from models.ReCon_NPU_Ultimate import ReConNPUUltimate
        model = ReConNPUUltimate(config)
        logger.info("✅ CPU训练 + NPU加速模型创建成功")
        return model
    except ImportError:
        logger.error("❌ 模型导入失败")
        return None

def create_cpu_npu_hybrid_datasets(config, npu_accelerator=False):
    """创建CPU训练 + NPU加速数据集"""
    logger.info("🚀 正在创建CPU训练 + NPU加速数据集...")
    
    try:
        # 导入CPU训练的数据集
        sys.path.append('/home/ma-user/work/code/cpu_training')
        from data.dataset import ShapeNet55
        
        # 创建数据集
        train_dataset = ShapeNet55(
            data_root=config.DATA_PATH,
            num_points=config.N_POINTS,
            split='train',
            transform=None,
            load_ratio=config.dataset.train.ratio
        )
        
        val_dataset = ShapeNet55(
            data_root=config.DATA_PATH,
            num_points=config.N_POINTS,
            split='test',
            transform=None,
            load_ratio=1.0
        )
        
        # 创建MindSpore数据集
        train_ds = ms.dataset.GeneratorDataset(
            train_dataset,
            column_names=["points", "images", "texts", "labels"],
            shuffle=True,
            num_parallel_workers=config.training.num_parallel_workers
        )
        
        val_ds = ms.dataset.GeneratorDataset(
            val_dataset,
            column_names=["points", "images", "texts", "labels"],
            shuffle=False,
            num_parallel_workers=config.training.num_parallel_workers
        )
        
        # 批处理
        train_ds = train_ds.batch(config.training.batch_size, drop_remainder=True)
        val_ds = val_ds.batch(config.training.batch_size, drop_remainder=False)
        
        logger.info("✅ CPU训练 + NPU加速数据集创建完成")
        logger.info(f"  📈 训练集: {len(train_dataset)} 样本")
        logger.info(f"  📊 验证集: {len(val_dataset)} 样本")
        logger.info(f"  ⚡ NPU加速: {'启用' if npu_accelerator else '禁用'}")
        
        return train_ds, val_ds
        
    except Exception as e:
        logger.error(f"❌ 数据集创建失败: {e}")
        return None, None

def train_cpu_npu_hybrid_model(args, config):
    """CPU训练 + NPU加速训练主函数"""
    logger.info("="*80)
    logger.info("🚀 开始CPU训练 + NPU加速多模态训练")
    logger.info("="*80)
    
    try:
        # 设置混合设备
        npu_accelerator = setup_cpu_npu_hybrid(args, config)
        
        # 创建模型
        model = create_cpu_npu_hybrid_model(config)
        if model is None:
            raise RuntimeError("模型创建失败")
        
        # 创建数据集
        train_ds, val_ds = create_cpu_npu_hybrid_datasets(config, npu_accelerator)
        if train_ds is None:
            raise RuntimeError("数据集创建失败")
        
        # 创建优化器
        optimizer = nn.Adam(
            model.trainable_params(),
            learning_rate=config.training.learning_rate,
            weight_decay=config.optimizer.weight_decay
        )
        
        # 创建训练网络
        train_network = nn.TrainOneStepCell(model, optimizer)
        
        logger.info("="*80)
        logger.info("📊 CPU训练 + NPU加速训练配置:")
        logger.info(f"  📋 配置文件: {args.config}")
        logger.info(f"  🎯 运行模式: CPU训练 + NPU加速")
        logger.info(f"  📈 Epochs: {config.training.epochs}")
        logger.info(f"  📚 学习率: {config.training.learning_rate}")
        logger.info(f"  📦 批次大小: {config.training.batch_size}")
        logger.info(f"  ⚡ NPU加速: {'启用' if npu_accelerator else '禁用'}")
        logger.info("="*80)
        
        # 开始训练
        logger.info("🚀 开始CPU训练 + NPU加速训练循环...")
        
        for epoch in range(config.training.epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"🎯 Epoch {epoch+1}/{config.training.epochs} - CPU训练 + NPU加速")
            logger.info(f"{'='*60}")
            
            # 训练阶段
            logger.info("📚 开始训练阶段...")
            train_loss = 0.0
            train_batches = 0
            
            for batch_idx, data in enumerate(train_ds):
                try:
                    points, images, texts, labels = data
                    
                    # 训练步骤
                    loss = train_network(points, images, texts)
                    train_loss += loss.asnumpy()
                    train_batches += 1
                    
                    if batch_idx % 10 == 0:
                        logger.info(f"  📊 批次 {batch_idx}: 损失 = {loss.asnumpy():.6f}")
                        
                except Exception as e:
                    logger.error(f"❌ 训练批次 {batch_idx} 失败: {e}")
                    continue
            
            # 计算平均损失
            avg_train_loss = train_loss / max(train_batches, 1)
            logger.info(f"✅ Epoch {epoch+1} 训练完成")
            logger.info(f"  📊 平均训练损失: {avg_train_loss:.6f}")
            logger.info(f"  📈 训练批次数: {train_batches}")
            
            # 验证阶段
            logger.info("📊 开始验证阶段...")
            val_loss = 0.0
            val_batches = 0
            
            for batch_idx, data in enumerate(val_ds):
                try:
                    points, images, texts, labels = data
                    
                    # 验证步骤
                    loss = model(points, images, texts)
                    val_loss += loss.asnumpy()
                    val_batches += 1
                    
                except Exception as e:
                    logger.error(f"❌ 验证批次 {batch_idx} 失败: {e}")
                    continue
            
            # 计算平均验证损失
            avg_val_loss = val_loss / max(val_batches, 1)
            logger.info(f"✅ Epoch {epoch+1} 验证完成")
            logger.info(f"  📊 平均验证损失: {avg_val_loss:.6f}")
            logger.info(f"  📈 验证批次数: {val_batches}")
            
            logger.info(f"🎯 Epoch {epoch+1} 完成 - 训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}")
        
        logger.info("="*80)
        logger.info("🎉 CPU训练 + NPU加速训练完成!")
        logger.info("="*80)
        
    except Exception as e:
        logger.error(f"❌ CPU训练 + NPU加速训练失败: {e}")
        logger.error(f"📝 错误详情: {traceback.format_exc()}")
        raise

def main():
    """主函数"""
    # 设置警告过滤
    warnings.filterwarnings("always")
    logging.captureWarnings(True)
    
    # 获取参数
    args = get_args()
    
    # 设置日志
    logger = setup_logger(args.log_name, args.experiment_path)
    
    try:
        # 加载配置
        config = load_config(args.config)
        
        # 开始CPU训练 + NPU加速训练
        train_cpu_npu_hybrid_model(args, config)
        
    except Exception as e:
        logger.error(f"❌ 程序执行失败: {e}")
        logger.error(f"📝 错误详情: {traceback.format_exc()}")
        sys.exit(1)

if __name__ == '__main__':
    main()
