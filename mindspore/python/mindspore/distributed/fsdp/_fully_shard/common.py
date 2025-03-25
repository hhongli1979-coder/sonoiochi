from typing import List, Optional
import mindspore as ms
from mindspore import _no_grad
from mindspore.communication import get_group_size, get_rank
from mindspore.mint.distributed import all_gather_into_tensor, reduce_scatter_tensor

@_no_grad()
def all_gather_copy_in(
    all_gather_inputs: List[ms.Tensor],
    inp_split_sizes: List[int],
    all_gather_input_numel: int,
    world_size: int,
    rank: int,
    dtype,
):
    all_gather_output = ms.ops.Zeros()(
        (all_gather_input_numel * world_size,), dtype
    )
    all_gather_input = all_gather_output.narrow(
        0, all_gather_input_numel * rank, all_gather_input_numel
    )
    foreach_copy_dsts = ms.ops.split(all_gather_input, inp_split_sizes)

    for dst, src in zip(foreach_copy_dsts, all_gather_inputs):
        dst.copy_(src)
    return all_gather_input, all_gather_output

@_no_grad()
def _all_gather_params(
    sharded_params: List[ms.Parameter],
    group_size: int,
    async_op: bool = False
) -> Optional[ms.Tensor]:
    """
    对分片参数执行all-gather操作
    
    Args:
        sharded_params: 分片参数列表
        group_size: 进程组大小
        async_op: 是否异步执行
        
    Returns:
        如果async_op为True,返回all-gather结果,否则返回None
    """
    inp_split_sizes = [p.numel() for p in sharded_params]
    all_gather_input_numel = sum(inp_split_sizes)
    flat_param, output = all_gather_copy_in(sharded_params, inp_split_sizes, all_gather_input_numel,
        group_size, get_rank(), sharded_params[0].dtype)

    # 执行all-gather
    comm_handle = all_gather_into_tensor(output, flat_param, async_op=True)
    print("all gather input:", flat_param.sum(), flat_param.shape, " output:", output.sum(), output.shape, flush=True)
    if async_op:
        return (comm_handle, output)
    return output

import mindspore as ms
from typing import List

def split_with_sizes(
    tensor: ms.Tensor, split_sizes: List[int], dim: int = 0
) -> List[ms.Tensor]:
    num_splits = len(split_sizes)
    splits = []
    start_idx = 0

    for i in range(num_splits):
        length = split_sizes[i]
        splits.append(ms.ops.narrow(tensor, dim, start_idx, length))
        start_idx += length
    return splits

@_no_grad()
def split_with_sizes_copy(tensor: ms.Tensor, split_sizes: List[int], dim: int = 0, out: Optional[List[ms.Tensor]] = None) -> list:
    """
    将tensor按照指定的sizes切分并拷贝到新的内存中
    
    Args:
        tensor: 输入tensor
        split_sizes: 每个切片的大小列表
        dim: 切分的维度
        
    Returns:
        切分后的tensor列表,每个tensor都是原始数据的拷贝
    """
    print("splitting ", tensor.shape, " with splits:", split_sizes, " and value:", tensor.sum(), flush=True)
    for x in out:
        print("got target ouput:", x.shape, flush=True)
    splits = split_with_sizes(tensor, split_sizes, dim=dim)
    
    for x in splits:
        print("got split:", x.size, flush=True)
    
    if out is None:
        pass
        # return [s.clone(memory_format=torch.contiguous_format) for s in splits]
    else:
        for output, split in zip(out, splits):
            output.resize(split.shape)
            # temp = ms.tensor(shape=output.shape, dtype=output.dtype)
            output.copy_(split)
            ## assign value 破坏了view，不可行
            # temp=split.contiguous()
            # output.assign_value(temp)
            # print("split/temp contiguous:", split.is_contiguous(), temp.is_contiguous(), output.sum(), " id: ", id(output), flush=True)
            pass
        return None

# def _pad_chunk(
#     tensors: List[Tensor],
#     dim: int,
#     num_chunks: int,
# ) -> List[Tensor]:
#     padded_tensors = []
#     for tensor in tensors:
#         tensor_size = tensor.size()
#         pad_along_dim = (tensor_size[dim] + num_chunks - 1) // num_chunks * num_chunks
#         if pad_along_dim != tensor_size[dim]:
#             # Use aten.constant_pad_nd instead of copy_ for functionalization
#             pad = [0] * 2 * (tensor.ndim - dim - 1) + [
#                 0,
#                 pad_along_dim - tensor_size[dim],
#             ]
#             tensor = aten.constant_pad_nd(tensor, pad, 0)
#         view_size = tensor_size[:dim] + torch.Size([num_chunks, -1])
#         padded_tensors.append(tensor.view(view_size))
#     return padded_tensors

@_no_grad()
def chunk_cat_for_reduce_scatter(unsharded_grads: List[ms.Tensor],
                                world_size: int) -> List[ms.Tensor]:
    concated_grads = ms.ops.concat(unsharded_grads, 1)
    split_sizes = [grad.shape[1] for grad in unsharded_grads]
    per_rank_size = concated_grads.shape[0] // world_size

    # 创建输出tensor
    shape  = (1,) + concated_grads.shape[1:]
    output = ms.ops.Zeros()(shape, concated_grads.dtype)

    print("in reduce scatter input and output: ", concated_grads.shape, output.shape, flush=True)
    
    reduce_scatter_tensor(output, ms.mint.div(concated_grads, world_size))
    
    grads = split_with_sizes(output.view(-1), split_sizes)
    
    return grads