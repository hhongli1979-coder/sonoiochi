"""
MindSpore版本的模型保存和加载工具
实现模型检查点的保存、加载和转换功能
"""

import mindspore as ms
import mindspore.nn as nn
from mindspore import save_checkpoint, load_checkpoint, load_param_into_net
import os
import json
import numpy as np
from collections import OrderedDict


def save_model_checkpoint(model, optimizer, epoch, loss, save_path, filename=None):
    """
    保存模型检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前轮次
        loss: 当前损失
        save_path: 保存路径
        filename: 文件名（可选）
    """
    if filename is None:
        filename = f"checkpoint_epoch_{epoch}.ckpt"
    
    # 确保保存目录存在
    os.makedirs(save_path, exist_ok=True)
    
    # 准备保存的数据
    save_dict = {
        'epoch': epoch,
        'loss': loss,
        'model_params': model.parameters_dict(),
        'optimizer_params': optimizer.parameters_dict()
    }
    
    # 保存检查点
    file_path = os.path.join(save_path, filename)
    save_checkpoint(save_dict, file_path)
    
    print(f"Checkpoint saved to {file_path}")
    
    return file_path


def load_model_checkpoint(model, optimizer, checkpoint_path):
    """
    加载模型检查点
    
    Args:
        model: 模型
        optimizer: 优化器
        checkpoint_path: 检查点路径
        
    Returns:
        epoch: 轮次
        loss: 损失
    """
    # 加载检查点
    checkpoint = load_checkpoint(checkpoint_path)
    
    # 加载模型参数
    if 'model_params' in checkpoint:
        load_param_into_net(model, checkpoint['model_params'])
    
    # 加载优化器参数
    if 'optimizer_params' in checkpoint:
        load_param_into_net(optimizer, checkpoint['optimizer_params'])
    
    # 获取训练状态
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0.0)
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Resuming from epoch {epoch} with loss {loss}")
    
    return epoch, loss


def save_best_model(model, optimizer, epoch, loss, best_loss, save_path, filename='best_model.ckpt'):
    """
    保存最佳模型
    
    Args:
        model: 模型
        optimizer: 优化器
        epoch: 当前轮次
        loss: 当前损失
        best_loss: 最佳损失
        save_path: 保存路径
        filename: 文件名
        
    Returns:
        best_loss: 更新后的最佳损失
        is_best: 是否是最佳模型
    """
    is_best = loss < best_loss
    
    if is_best:
        # 保存最佳模型
        file_path = os.path.join(save_path, filename)
        save_model_checkpoint(model, optimizer, epoch, loss, save_path, filename)
        best_loss = loss
        print(f"New best model saved with loss {loss}")
    
    return best_loss, is_best


def save_model_summary(model, save_path, filename='model_summary.json'):
    """
    保存模型摘要信息
    
    Args:
        model: 模型
        save_path: 保存路径
        filename: 文件名
    """
    summary = {
        'total_params': 0,
        'trainable_params': 0,
        'non_trainable_params': 0,
        'layers': []
    }
    
    # 统计参数
    for name, param in model.parameters_and_names():
        param_count = param.size
        summary['total_params'] += param_count
        
        if param.requires_grad:
            summary['trainable_params'] += param_count
        else:
            summary['non_trainable_params'] += param_count
        
        summary['layers'].append({
            'name': name,
            'shape': list(param.shape),
            'dtype': str(param.dtype),
            'requires_grad': param.requires_grad,
            'param_count': param_count
        })
    
    # 保存摘要
    file_path = os.path.join(save_path, filename)
    with open(file_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Model summary saved to {file_path}")
    print(f"Total parameters: {summary['total_params']:,}")
    print(f"Trainable parameters: {summary['trainable_params']:,}")
    print(f"Non-trainable parameters: {summary['non_trainable_params']:,}")


def convert_pytorch_to_mindspore(pytorch_checkpoint_path, mindspore_save_path, model_mapping=None):
    """
    将PyTorch检查点转换为MindSpore格式
    
    Args:
        pytorch_checkpoint_path: PyTorch检查点路径
        mindspore_save_path: MindSpore保存路径
        model_mapping: 参数名映射字典（可选）
    """
    try:
        import torch
        
        # 加载PyTorch检查点
        pytorch_checkpoint = torch.load(pytorch_checkpoint_path, map_location='cpu')
        
        # 转换参数
        mindspore_params = {}
        
        if 'state_dict' in pytorch_checkpoint:
            state_dict = pytorch_checkpoint['state_dict']
        else:
            state_dict = pytorch_checkpoint
        
        for key, value in state_dict.items():
            # 处理参数名映射
            if model_mapping and key in model_mapping:
                new_key = model_mapping[key]
            else:
                new_key = key
            
            # 转换张量格式
            if isinstance(value, torch.Tensor):
                # 转换为numpy数组
                numpy_value = value.detach().cpu().numpy()
                # 创建MindSpore参数
                mindspore_params[new_key] = ms.Parameter(ms.Tensor(numpy_value))
        
        # 保存MindSpore检查点
        save_checkpoint(mindspore_params, mindspore_save_path)
        
        print(f"PyTorch checkpoint converted and saved to {mindspore_save_path}")
        
    except ImportError:
        print("PyTorch not available. Please install PyTorch to use this function.")
    except Exception as e:
        print(f"Error converting checkpoint: {e}")


def create_checkpoint_manager(save_path, max_to_keep=5):
    """
    创建检查点管理器
    
    Args:
        save_path: 保存路径
        max_to_keep: 最大保存数量
        
    Returns:
        checkpoint_manager: 检查点管理器
    """
    class CheckpointManager:
        def __init__(self, save_path, max_to_keep):
            self.save_path = save_path
            self.max_to_keep = max_to_keep
            self.checkpoints = []
            os.makedirs(save_path, exist_ok=True)
        
        def save(self, model, optimizer, epoch, loss, is_best=False):
            """保存检查点"""
            # 创建检查点文件名
            checkpoint_name = f"checkpoint_epoch_{epoch}.ckpt"
            checkpoint_path = os.path.join(self.save_path, checkpoint_name)
            
            # 保存检查点
            save_model_checkpoint(model, optimizer, epoch, loss, self.save_path, checkpoint_name)
            
            # 更新检查点列表
            self.checkpoints.append({
                'path': checkpoint_path,
                'epoch': epoch,
                'loss': loss,
                'is_best': is_best
            })
            
            # 按损失排序
            self.checkpoints.sort(key=lambda x: x['loss'])
            
            # 删除多余的检查点
            if len(self.checkpoints) > self.max_to_keep:
                # 保留最佳的几个检查点
                checkpoints_to_remove = self.checkpoints[self.max_to_keep:]
                for checkpoint in checkpoints_to_remove:
                    if os.path.exists(checkpoint['path']):
                        os.remove(checkpoint['path'])
                        print(f"Removed checkpoint: {checkpoint['path']}")
                
                self.checkpoints = self.checkpoints[:self.max_to_keep]
        
        def get_best_checkpoint(self):
            """获取最佳检查点"""
            if self.checkpoints:
                return self.checkpoints[0]
            return None
        
        def get_latest_checkpoint(self):
            """获取最新检查点"""
            if self.checkpoints:
                return max(self.checkpoints, key=lambda x: x['epoch'])
            return None
        
        def list_checkpoints(self):
            """列出所有检查点"""
            return self.checkpoints
    
    return CheckpointManager(save_path, max_to_keep)


def load_model_from_config(model, config_path):
    """
    从配置文件加载模型
    
    Args:
        model: 模型
        config_path: 配置文件路径
        
    Returns:
        model: 加载配置的模型
    """
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # 应用配置到模型
        for param_name, param_config in config.get('parameters', {}).items():
            if hasattr(model, param_name):
                param = getattr(model, param_name)
                if 'value' in param_config:
                    param.set_data(ms.Tensor(param_config['value']))
                if 'requires_grad' in param_config:
                    param.requires_grad = param_config['requires_grad']
        
        print(f"Model configuration loaded from {config_path}")
    
    return model


# 测试函数
def test_checkpoint():
    """测试检查点功能"""
    from mindspore import context
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建简单模型
    model = nn.SequentialCell(
        nn.Dense(10, 20),
        nn.ReLU(),
        nn.Dense(20, 1)
    )
    
    # 创建优化器
    optimizer = nn.Adam(model.trainable_params())
    
    # 创建检查点管理器
    checkpoint_manager = create_checkpoint_manager("./test_checkpoints", max_to_keep=3)
    
    # 模拟训练过程
    for epoch in range(5):
        loss = 1.0 / (epoch + 1)  # 模拟损失下降
        is_best = epoch == 4  # 最后一个epoch作为最佳
        
        # 保存检查点
        checkpoint_manager.save(model, optimizer, epoch, loss, is_best)
    
    # 列出检查点
    checkpoints = checkpoint_manager.list_checkpoints()
    print(f"Saved checkpoints: {len(checkpoints)}")
    
    # 获取最佳检查点
    best_checkpoint = checkpoint_manager.get_best_checkpoint()
    if best_checkpoint:
        print(f"Best checkpoint: epoch {best_checkpoint['epoch']}, loss {best_checkpoint['loss']}")
    
    # 保存模型摘要
    save_model_summary(model, "./test_checkpoints")


if __name__ == "__main__":
    test_checkpoint()
