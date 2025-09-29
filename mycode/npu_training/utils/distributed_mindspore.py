"""
MindSpore分布式训练配置
实现分布式训练环境设置和工具函数
"""

import mindspore as ms
import mindspore.nn as nn
from mindspore import context
from mindspore.communication import init, get_rank, get_world_size
import os


def init_distributed_training(backend='nccl', rank=0, world_size=1, device_id=0):
    """
    初始化MindSpore分布式训练环境
    
    Args:
        backend: 通信后端 ('nccl', 'hccl', 'gloo')
        rank: 当前进程排名
        world_size: 总进程数
        device_id: 设备ID
    """
    # 设置分布式环境变量
    os.environ['RANK_ID'] = str(rank)
    os.environ['RANK_SIZE'] = str(world_size)
    os.environ['DEVICE_ID'] = str(device_id)
    
    # 初始化分布式通信
    if backend == 'nccl':
        init('nccl')
    elif backend == 'hccl':
        init('hccl')
    else:
        init('gloo')
    
    # 设置设备上下文
    context.set_context(
        mode=context.GRAPH_MODE,
        device_target="GPU",
        device_id=device_id
    )
    
    # 设置自动并行
    context.set_auto_parallel_context(
        parallel_mode=context.ParallelMode.DATA_PARALLEL,
        gradients_mean=True,
        device_num=world_size
    )
    
    print(f"Distributed training initialized: rank={get_rank()}, world_size={get_world_size()}")


def create_distributed_model(model, device_num=1):
    """
    创建分布式模型
    
    Args:
        model: 原始模型
        device_num: 设备数量
        
    Returns:
        distributed_model: 分布式模型
    """
    if device_num > 1:
        # 使用数据并行
        distributed_model = nn.DistributedDataParallel(model)
    else:
        distributed_model = model
    
    return distributed_model


def create_distributed_optimizer(optimizer, device_num=1):
    """
    创建分布式优化器
    
    Args:
        optimizer: 原始优化器
        device_num: 设备数量
        
    Returns:
        distributed_optimizer: 分布式优化器
    """
    if device_num > 1:
        # 使用分布式优化器
        distributed_optimizer = nn.DistributedOptimizer(optimizer)
    else:
        distributed_optimizer = optimizer
    
    return distributed_optimizer


def create_distributed_dataloader(dataset, batch_size, device_num=1, shuffle=True):
    """
    创建分布式数据加载器
    
    Args:
        dataset: 数据集
        batch_size: 批次大小
        device_num: 设备数量
        shuffle: 是否打乱数据
        
    Returns:
        dataloader: 分布式数据加载器
    """
    if device_num > 1:
        # 创建分布式采样器
        sampler = ms.dataset.DistributedSampler(
            dataset,
            num_shards=device_num,
            shard_id=get_rank(),
            shuffle=shuffle
        )
        
        # 创建数据加载器
        dataloader = ms.dataset.GeneratorDataset(
            dataset,
            column_names=["data", "label"],
            sampler=sampler,
            num_parallel_workers=4
        )
    else:
        # 创建普通数据加载器
        dataloader = ms.dataset.GeneratorDataset(
            dataset,
            column_names=["data", "label"],
            shuffle=shuffle,
            num_parallel_workers=4
        )
    
    # 设置批次大小
    dataloader = dataloader.batch(batch_size, drop_remainder=True)
    
    return dataloader


def sync_batch_norm(model):
    """
    同步批归一化层
    
    Args:
        model: 模型
        
    Returns:
        model: 同步批归一化的模型
    """
    for name, module in model.cells_and_names():
        if isinstance(module, nn.BatchNorm1d):
            # 替换为同步批归一化
            sync_bn = nn.SyncBatchNorm(
                num_features=module.num_features,
                eps=module.eps,
                momentum=module.momentum,
                affine=module.affine,
                track_running_stats=module.track_running_stats
            )
            # 复制参数
            sync_bn.gamma = module.gamma
            sync_bn.beta = module.beta
            sync_bn.moving_mean = module.moving_mean
            sync_bn.moving_variance = module.moving_variance
            
            # 替换模块
            setattr(model, name, sync_bn)
    
    return model


def all_reduce_tensor(tensor, op='sum'):
    """
    全局归约张量
    
    Args:
        tensor: 输入张量
        op: 归约操作 ('sum', 'mean', 'max', 'min')
        
    Returns:
        reduced_tensor: 归约后的张量
    """
    from mindspore.communication import AllReduce
    
    if get_world_size() > 1:
        all_reduce = AllReduce(op)
        reduced_tensor = all_reduce(tensor)
    else:
        reduced_tensor = tensor
    
    return reduced_tensor


def broadcast_tensor(tensor, src=0):
    """
    广播张量
    
    Args:
        tensor: 输入张量
        src: 源进程排名
        
    Returns:
        broadcasted_tensor: 广播后的张量
    """
    from mindspore.communication import Broadcast
    
    if get_world_size() > 1:
        broadcast = Broadcast(root_rank=src)
        broadcasted_tensor = broadcast(tensor)
    else:
        broadcasted_tensor = tensor
    
    return broadcasted_tensor


def gather_tensor(tensor, dst=0):
    """
    收集张量
    
    Args:
        tensor: 输入张量
        dst: 目标进程排名
        
    Returns:
        gathered_tensor: 收集后的张量
    """
    from mindspore.communication import Gather
    
    if get_world_size() > 1:
        gather = Gather(root_rank=dst)
        gathered_tensor = gather(tensor)
    else:
        gathered_tensor = tensor
    
    return gathered_tensor


def barrier():
    """同步所有进程"""
    if get_world_size() > 1:
        from mindspore.communication import Barrier
        barrier = Barrier()
        barrier()


# 分布式训练管理器
class DistributedTrainingManager:
    """分布式训练管理器"""
    
    def __init__(self, backend='nccl', rank=0, world_size=1, device_id=0):
        self.backend = backend
        self.rank = rank
        self.world_size = world_size
        self.device_id = device_id
        
        # 初始化分布式环境
        init_distributed_training(backend, rank, world_size, device_id)
    
    def create_distributed_model(self, model):
        """创建分布式模型"""
        return create_distributed_model(model, self.world_size)
    
    def create_distributed_optimizer(self, optimizer):
        """创建分布式优化器"""
        return create_distributed_optimizer(optimizer, self.world_size)
    
    def create_distributed_dataloader(self, dataset, batch_size, shuffle=True):
        """创建分布式数据加载器"""
        return create_distributed_dataloader(dataset, batch_size, self.world_size, shuffle)
    
    def sync_batch_norm(self, model):
        """同步批归一化"""
        return sync_batch_norm(model)
    
    def all_reduce_tensor(self, tensor, op='sum'):
        """全局归约张量"""
        return all_reduce_tensor(tensor, op)
    
    def broadcast_tensor(self, tensor, src=0):
        """广播张量"""
        return broadcast_tensor(tensor, src)
    
    def gather_tensor(self, tensor, dst=0):
        """收集张量"""
        return gather_tensor(tensor, dst)
    
    def barrier(self):
        """同步所有进程"""
        barrier()
    
    def is_master(self):
        """判断是否为主进程"""
        return self.rank == 0


# 测试函数
def test_distributed():
    """测试分布式训练功能"""
    # 模拟单机环境
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    
    # 创建分布式管理器
    manager = DistributedTrainingManager(backend='gloo', rank=0, world_size=1, device_id=0)
    
    # 创建简单模型
    model = nn.Dense(10, 1)
    
    # 创建分布式模型
    distributed_model = manager.create_distributed_model(model)
    print(f"Distributed model created: {type(distributed_model)}")
    
    # 测试张量操作
    import numpy as np
    tensor = ms.Tensor(np.random.randn(10), ms.float32)
    
    reduced_tensor = manager.all_reduce_tensor(tensor)
    print(f"All-reduce tensor shape: {reduced_tensor.shape}")
    
    broadcasted_tensor = manager.broadcast_tensor(tensor)
    print(f"Broadcast tensor shape: {broadcasted_tensor.shape}")


if __name__ == "__main__":
    test_distributed()
