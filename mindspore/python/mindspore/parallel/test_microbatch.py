import numpy as np
import mindspore as ms
from mindspore import nn, Tensor, ops
from mindspore.parallel.mpmd.pipeline_parallel import _MicroBatch


def test_micro_batch():
    """
    测试_MicroBatch类的功能
    """
    # 设置随机种子以确保可重复性
    ms.set_seed(42)

    # 创建测试数据
    batch_size = 16
    hidden_size = 8
    micro_batch_num = 4

    # 创建输入张量
    x = Tensor(np.random.randn(batch_size, hidden_size).astype(np.float32))
    print(f"原始输入形状: {x.shape}")
    print(f"原始输入数据 (前5行):\n{x.asnumpy()[:5]}")

    # 创建_MicroBatch实例,初始化
    micro_batch = _MicroBatch(micro_batch_num=micro_batch_num, args_batch_dim=[0])

    # 执行微批次分割--执行方法，对[x]进行分割
    args_after_split, kwargs_after_split = micro_batch([x], {})

    print(f"\n分割为 {micro_batch_num} 个微批次")

    # 检查分割结果
    for i, micro_args in enumerate(args_after_split):
        micro_x = micro_args[0]
        print(f"微批次 {i} 形状: {micro_x.shape}")
        print(f"微批次 {i} 数据 (前3行):\n{micro_x.asnumpy()[:3]}")
        print("-" * 50)

    # 验证分割是否正确，自己分割后再拼接，看看两者结果是否相同
    original_data = x.asnumpy()
    reconstructed_data = np.concatenate([args[0].asnumpy() for args in args_after_split], axis=0)

    print(f"原始数据与重构数据是否一致: {np.allclose(original_data, reconstructed_data)}")

    # 测试带有关键字参数的情况
    print("\n" + "=" * 50)
    print("测试带有关键字参数的情况")

    # 创建另一个输入张量作为关键字参数
    y = Tensor(np.random.randn(batch_size, hidden_size).astype(np.float32))
    print(f"关键字参数输入形状: {y.shape}")

    # 创建_MicroBatch实例，指定关键字参数的批次维度
    micro_batch_kwargs = _MicroBatch(
        micro_batch_num=micro_batch_num,
        args_batch_dim=[0],
        kwargs_batch_dim={"input_y": 0}
    )

    # 执行微批次分割
    kwargs = {"input_y": y}
    args_after_split, kwargs_after_split = micro_batch_kwargs([x], kwargs)

    print(f"\n分割为 {micro_batch_num} 个微批次 (含关键字参数)")

    # 检查分割结果
    for i, (micro_args, micro_kwargs) in enumerate(zip(args_after_split, kwargs_after_split)):
        micro_x = micro_args[0]
        micro_y = micro_kwargs["input_y"]
        print(f"微批次 {i}:")
        print(f"  位置参数形状: {micro_x.shape}")
        print(f"  关键字参数形状: {micro_y.shape}")
        print("-" * 30)

    # 验证关键字参数分割是否正确
    original_y_data = y.asnumpy()
    reconstructed_y_data = np.concatenate([kwargs["input_y"].asnumpy() for kwargs in kwargs_after_split], axis=0)

    print(f"关键字参数原始数据与重构数据是否一致: {np.allclose(original_y_data, reconstructed_y_data)}")


def test_micro_batch_with_layout():
    """
    测试带布局信息的_MicroBatch功能
    """
    print("\n" + "=" * 80)
    print("测试带布局信息的_MicroBatch功能")

    # 初始化分布式环境
    ms.communication.init("hccl")
    rank = ms.communication.get_rank()
    size = ms.communication.get_group_size()

    # 创建测试数据
    batch_size = 12
    hidden_size = 6
    micro_batch_num = 3

    # 创建布局信息
    layout = ms.parallel.Layout((size, 1), ("dp", "mp"), list(range(size)))

    # 创建输入张量并应用布局
    x_data = np.random.randn(batch_size, hidden_size).astype(np.float32)
    x = Tensor(x_data)
    x = x.local_to_global(layout.shard((1, 1)))  # 应用布局

    print(f"Rank {rank}: 原始输入形状: {x.shape}")
    print(f"Rank {rank}: 原始输入布局: {x.layout}")

    # 创建_MicroBatch实例
    micro_batch = _MicroBatch(micro_batch_num=micro_batch_num, args_batch_dim=[0])

    # 执行微批次分割
    args_after_split, kwargs_after_split = micro_batch([x], {})

    print(f"Rank {rank}: 分割为 {micro_batch_num} 个微批次")

    # 检查分割结果
    for i, micro_args in enumerate(args_after_split):
        micro_x = micro_args[0]
        print(f"Rank {rank}: 微批次 {i} 形状: {micro_x.shape}")
        print(f"Rank {rank}: 微批次 {i} 布局: {micro_x.layout}")

        # 检查布局是否保持一致
        if micro_x.layout is not None:
            print(f"Rank {rank}: 布局一致性: {micro_x.layout == x.layout}")
        print("-" * 40)


if __name__ == "__main__":
    # 测试基本功能
    test_micro_batch()

    # 测试带布局的功能（需要在分布式环境下运行）
    # test_micro_batch_with_layout()