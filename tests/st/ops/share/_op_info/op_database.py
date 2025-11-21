# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Utility helpers for operation testing.

This module provides:
- Sample input builders for add/sub ops (including alpha cases).
- Dynamic-shape input builders for rank/shape dynamism.
- Gradient wrappers for ops with kwargs.
- The operator database (op_db) and get_op_info accessor.
"""
import functools
from typing import Dict, Optional
import torch
import mindspore as ms
from mindspore import mint, mutable
from tests.st.ops.share._op_info.op_info import OpInfo, BinaryOpInfo, UnaryOpInfo
from tests.st.ops.share._op_info.op_info import basic_reference_inputs_binary_op_common_func
from tests.st.ops.share._op_info.op_common import dtypes_as_torch, dtypes_extra_uint
from tests.st.ops.share._op_info.op_common import SMALL_DIM_SIZE
from tests.st.ops.share._internal.utils import OpSampleInput, OpDynamicInput, OpErrorInput, make_tensor


# op_basic_reference_inputs_func for ops
def basic_sample_inputs_add_sub_ext(
    op_info: OpInfo,
    dtype,
    device=None,
    **kwargs
):
    '''
    Generate sample inputs for add/sub ops including extra alpha cases.
    Args:
        op_info: OpInfo object.
        dtype: Data type of the tensors.
        device: Device of the tensors.
        kwargs: Additional keyword arguments.
    Returns:
        Generator of OpSampleInput objects.
    '''
    yield from basic_reference_inputs_binary_op_common_func(op_info, dtype, device, **kwargs)

    S = SMALL_DIM_SIZE
    # Adds alpha kwarg cases
    make_arg = functools.partial(make_tensor, device=device, dtype=dtype)
    _input = make_arg((S, S))
    _other = make_arg((S, S))
    if dtype is not ms.bool_:
        yield OpSampleInput(
            op_input=_input,
            op_args=(_other,),
            op_kwargs={'alpha': 2},
            sample_name=op_info.name
        )
    else:
        yield OpSampleInput(
            op_input=_input,
            op_args=(_other,),
            op_kwargs={'alpha': True},
            sample_name=op_info.name
        )

    neg_alpha = -0.1415 if (dtype.is_floating_point or dtype.is_complex) else -3
    if dtype in dtypes_extra_uint:
        neg_alpha = abs(neg_alpha)

    _input = make_arg((S, S))
    _other = make_arg((S, S))
    if dtype is not ms.bool_:
        yield OpSampleInput(
            op_input=_input,
            op_args=(_other,),
            op_kwargs={'alpha': neg_alpha},
            sample_name=op_info.name
        )
    else:
        yield OpSampleInput(
            op_input=_input,
            op_args=(_other,),
            op_kwargs={'alpha': False},
            sample_name=op_info.name
        )

# op_dynamic_inputs_func for ops
def dynamic_sample_inputs_add_sub_ext(
    op_info: OpInfo,
    dtype=None,
    device=None,
    **kwargs
):
    '''
    Generate dynamic inputs for add/sub_ext ops.
    Args:
        op_info: OpInfo object.
        dtype: Data type of the tensors.
        device: Device of the tensors.
        kwargs: Additional keyword arguments.
    Returns:
        Generator of OpDynamicInput objects.
    '''
    make_func = functools.partial(make_tensor, dtype=dtype, device=device)
    if not kwargs.get("only_dynamic_rank", False):
        # add/sub_ext dynamic shape
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=(None, None, None, None, None), dtype=dtype),
                op_args=(ms.Tensor(shape=(None, None, None, 1, None), dtype=dtype),),
                op_kwargs={"alpha": mutable(input_data=3.3, dynamic_len=False)},
                sample_name=f'{op_info.name}_dynamic_shape_compile_input'
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(5, 5, 8, 5, 4)),
                    op_args=(make_func(shape=(5, 5, 8, 1, 4)),),
                    op_kwargs={"alpha": mutable(input_data=4.3, dynamic_len=False)},
                    sample_name=f'{op_info.name}_dynamic_shape_running_input'
                ),
                OpSampleInput(
                    op_input=make_func(shape=(9, 9, 8, 8, 4)),
                    op_args=(make_func(shape=(9, 9, 8, 1, 4)),),
                    op_kwargs={"alpha": mutable(input_data=-2.1, dynamic_len=False)},
                    sample_name=f'{op_info.name}_dynamic_shape_running_input'
                ),
            )
        )
    if not kwargs.get("only_dynamic_shape", False):
        # add/sub_ext dynamic rank
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=None, dtype=dtype),
                op_args=(ms.Tensor(shape=None, dtype=dtype),),
                op_kwargs={"alpha": mutable(input_data=2.33, dynamic_len=False)},
                sample_name=f'{op_info.name}_dynamic_rank_compile_input'
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(5, 5)),
                    op_args=(make_func(shape=(5, 5)),),
                    op_kwargs={"alpha": mutable(input_data=9.6, dynamic_len=False)},
                    sample_name=f'{op_info.name}_dynamic_rank_running_input'
                ),
                OpSampleInput(
                    op_input=make_func(shape=(9, 9, 7)),
                    op_args=(make_func(shape=(9, 9, 7)),),
                    op_kwargs={"alpha": mutable(input_data=10.10, dynamic_len=False)},
                    sample_name=f'{op_info.name}_dynamic_rank_running_input'
                ),
            )
        )

# op_error_inputs_func for ops
def error_inputs_add_sub_ext_func(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate error inputs for add/sub_ext ops.
    '''
    # other shape does not match input
    yield OpErrorInput(
        op_sample_input=OpSampleInput(
            op_input=make_tensor(shape=(2,), dtype=ms.float32),
            op_args=(make_tensor(shape=(3,), dtype=ms.float32),),
            op_kwargs={},
            sample_name=op_info.name,
        ),
        op_error_type=ValueError,
        op_error_info='other shape does not match input',
    )
    # other is not tensor or number
    yield OpErrorInput(
        op_sample_input=OpSampleInput(
            op_input=make_tensor(shape=(2,), dtype=ms.float32),
            op_args=((1, 2),),
            op_kwargs={},
            sample_name=op_info.name,
        ),
        op_error_type=TypeError,
        op_error_info='other is not tensor or number',
    )

# op_func_without_kwargs, used by gradient comparison if there are kwargs in op
def add_ext_func_grad_without_kwargs(x, y, alpha=1):
    return mint.add(x, y, alpha=alpha)

def sub_ext_func_grad_without_kwargs(x, y, alpha=1):
    return mint.sub(x, y, alpha=alpha)

# wrap tensor method for tanh
def tensor_tanh_ms(op_input):
    return op_input.tanh()

def tensor_tanh_torch(op_input):
    return op_input.tanh()

def tensor_eq_ms(op_input, x):
    return op_input.eq(x)

def tensor_eq_torch(op_input, x):
    return op_input.eq(x)

def tensor_greater_equal_ms(op_input, x):
    return op_input.greater_equal(x)

def tensor_greater_equal_torch(op_input, x):
    return op_input.greater_equal(x)

def tensor_greater_ms(op_input, x):
    return op_input.greater(x)

def tensor_greater_torch(op_input, x):
    return op_input.greater(x)

def tensor_less_equal_ms(op_input, x):
    return op_input.less_equal(x)

def tensor_less_equal_torch(op_input, x):
    return op_input.less_equal(x)

def tensor_less_ms(op_input, x):
    return op_input.less(x)

def tensor_less_torch(op_input, x):
    return op_input.less(x)

def tensor_ne_ms(op_input, x):
    return op_input.ne(x)

def tensor_ne_torch(op_input, x):
    return op_input.ne(x)

# wrap nn method for tanh
def nn_tanh_ms(op_input):
    return mint.nn.Tanh()(op_input)

def nn_tanh_torch(op_input):
    return torch.nn.Tanh()(op_input)

def nn_functional_selu_ms(op_input):
    return mint.nn.functional.selu(op_input)

def nn_functional_selu_torch(op_input):
    return torch.nn.functional.selu(op_input)

# sample inputs functions for chunk
def basic_sample_inputs_mint_chunk(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate basic sample inputs for mint.chunk op.
    '''
    S = SMALL_DIM_SIZE
    make_arg = functools.partial(make_tensor, device=device, dtype=dtype)

    cases = (
        ((S, S, S), (2,)),     # chunks only
        ((S, S, S), (S, 1)),   # chunks=S, dim=1
        ((S, S, S), (S, -1)),  # chunks=S, dim=-1
    )
    for shape, args in cases:
        yield OpSampleInput(
            op_input=make_arg(shape),
            op_args=args,
            op_kwargs={},
            sample_name=op_info.name,
        )

def extra_sample_inputs_mint_chunk(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate extra sample inputs for mint.chunk op.
    '''
    make_arg = functools.partial(make_tensor, device=device, dtype=dtype)

    # 0D is not supported by mint.chunk, will be added to error cases later
    cases = (
        ((3,), 5, 0),                      # 1D: ragged last (chunks > size), dim=0
        ((3, 6), 3, 1),                    # 2D: equal split, dim=1
        ((2, 3, 4), 3, -1),                # 3D: non-equal split, last dim
        ((2, 2, 2, 2), 2, 0),              # 4D: equal split, dim=0
        ((2, 2, 2, 3, 2), 2, 3),           # 5D: non-equal split, dim=3
        ((2, 2, 2, 2, 2, 3), 4, 5),        # 6D: ragged last (chunks > size), dim=5
        ((2, 2, 2, 2, 2, 2, 3), 2, -1),    # 7D: non-equal split, last dim
        ((2, 2, 2, 2, 2, 2, 2, 4), 2, 7),  # 8D: equal split, dim=7
    )
    for shape, chunks, dim in cases:
        yield OpSampleInput(
            op_input=make_arg(shape),
            op_args=(chunks, dim),
            op_kwargs={},
            sample_name=op_info.name,
        )

def dynamic_sample_inputs_mint_chunk(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate dynamic sample inputs for mint.chunk op.
    '''
    # chunk infer does NOT support dynamic rank and does NOT support the case
    # when the dimension specified by `dim` is dynamic. So we ensure the `dim`
    # dimension size is static at compile time, while other dimensions can be dynamic.
    make_func = functools.partial(make_tensor, dtype=dtype, device=device)

    if not kwargs.get("only_dynamic_rank", False):
        # Case A: 2D input, dim=1 static, other dim dynamic
        chunks, dim = 4, 1
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=(None, 6), dtype=dtype),  # dim=1 is static 6
                op_args=(chunks, dim),
                op_kwargs={},
                sample_name=f"{op_info.name}_dynamic_shape_compile_input_A",
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(3, 6)),
                    op_args=(chunks, dim),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_A",
                ),
                OpSampleInput(
                    op_input=make_func(shape=(5, 6)),
                    op_args=(chunks, dim),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_A",
                ),
            ),
        )

        # Case B: 3D input, dim=0 static, other dims dynamic
        chunks, dim = 3, 0
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=(6, None, 2), dtype=dtype),  # dim=0 is static 6
                op_args=(chunks, dim),
                op_kwargs={},
                sample_name=f"{op_info.name}_dynamic_shape_compile_input_B",
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(6, 3, 2)),
                    op_args=(chunks, dim),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_B",
                ),
                OpSampleInput(
                    op_input=make_func(shape=(6, 5, 2)),
                    op_args=(chunks, dim),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_B",
                ),
            ),
        )

# sample inputs functions for gather
def basic_sample_inputs_mint_gather(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate basic sample inputs for mint.gather op.
    Cover 1D/2D common cases.
    '''
    S = SMALL_DIM_SIZE
    make_x = functools.partial(make_tensor, device=device, dtype=dtype)

    # index helper: default int64, low=0; call with shape=..., high=extent
    make_index = functools.partial(make_tensor, device=device, low=0, dtype=ms.int64)

    # 1D: dim=0, index length <= extent
    x_shape = (S,)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(0, make_index(shape=(S,), high=x_shape[0])),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 2D: dim=0 and dim=1
    x_shape = (S, S)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(0, make_index(shape=(S, S), high=x_shape[0])),
        op_kwargs={},
        sample_name=op_info.name,
    )
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(1, make_index(shape=(S, S // 2), high=x_shape[1])),
        op_kwargs={},
        sample_name=op_info.name,
    )


def extra_sample_inputs_mint_gather(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate extra sample inputs for mint.gather op.
    Requirements:
    - cover 0D and 3D..8D (1D/2D already included in basic).
    - include an empty index case.
    Keep shapes small for resource efficiency.
    '''
    S = SMALL_DIM_SIZE
    make_x = functools.partial(make_tensor, device=device, dtype=dtype)
    make_index = functools.partial(make_tensor, device=device, low=0, dtype=ms.int64)

    # 0D scalar input, dim=0, index: scalar 0
    x_shape = ()
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(0, make_index(shape=(), high=1)),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # Empty index tensor case (1D input). Although 1D was in basic, this is a distinct edge case.
    x_shape = (S,)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(0, make_index(shape=(0,), high=1, dtype=ms.int32)),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 3D: gather along middle dim (dim=1)
    x_shape = (2, 3, 4)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(1, make_index(shape=(2, 2, 4), high=x_shape[1])),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 4D: negative dim (-1)
    x_shape = (2, 2, 3, 2)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(-1, make_index(shape=(2, 2, 3, 1), high=x_shape[-1])),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 5D: dim=3, non-dim axes of index <= input
    x_shape = (2, 2, 2, 3, 2)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(3, make_index(shape=(2, 2, 2, 2, 2), high=x_shape[3])),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 6D: dim=0
    x_shape = (3, 2, 2, 2, 2, 2)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(0, make_index(shape=(2, 2, 2, 2, 2, 2), high=x_shape[0])),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 7D: last dim
    x_shape = (2, 2, 2, 2, 2, 2, 3)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(-1, make_index(shape=(2, 2, 2, 2, 2, 2, 2), high=x_shape[-1])),
        op_kwargs={},
        sample_name=op_info.name,
    )

    # 8D: dim=5
    x_shape = (2, 2, 2, 2, 2, 4, 2, 2)
    yield OpSampleInput(
        op_input=make_x(x_shape),
        op_args=(5, make_index(shape=(2, 2, 2, 2, 2, 2, 2, 2), high=x_shape[5])),
        op_kwargs={},
        sample_name=op_info.name,
    )


def dynamic_sample_inputs_mint_gather(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate dynamic sample inputs for mint.gather op.
    Consider both dynamic_shape and dynamic_rank.
    Notes per infer logic (gather_d.cc):
      - dim should be a scalar constant.
      - index.rank must equal input.rank.
      - For non-dim axes, dynamic shapes lead to retry; so keep non-dim axes static at compile time.
    '''
    make_func = functools.partial(make_tensor, dtype=dtype, device=device)

    if not kwargs.get("only_dynamic_rank", False):
        # Dynamic shape case 1: 2D input, dim=1 static length, axis 0 static at compile time
        dim = 1
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=(5, None), dtype=dtype),  # non-dim axis (0) static
                op_args=(dim, ms.Tensor(shape=(5, None), dtype=ms.int64)),  # index dim-axis length dynamic
                op_kwargs={},
                sample_name=f"{op_info.name}_dynamic_shape_compile_input_A",
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(5, 6)),
                    op_args=(dim, make_tensor(shape=(5, 3), dtype=ms.int64, device=device, low=0, high=6)),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_A",
                ),
                OpSampleInput(
                    op_input=make_func(shape=(5, 8)),
                    op_args=(dim, make_tensor(shape=(5, 4), dtype=ms.int64, device=device, low=0, high=8)),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_A",
                ),
            ),
        )

        # Dynamic shape case 2: 3D input, dim=0 (static), other axes dynamic only on input
        dim = 0
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=(6, None, 2), dtype=dtype),  # dim axis static
                op_args=(dim, ms.Tensor(shape=(None, 2, 2), dtype=ms.int64)),  # index dim-axis length dynamic
                op_kwargs={},
                sample_name=f"{op_info.name}_dynamic_shape_compile_input_B",
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(6, 3, 2)),
                    op_args=(dim, make_tensor(shape=(3, 2, 2), dtype=ms.int64, device=device, low=0, high=6)),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_B",
                ),
                OpSampleInput(
                    op_input=make_func(shape=(6, 5, 2)),
                    op_args=(dim, make_tensor(shape=(4, 2, 2), dtype=ms.int64, device=device, low=0, high=6)),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_shape_running_input_B",
                ),
            ),
        )

    if not kwargs.get("only_dynamic_shape", False):
        # Dynamic rank case: input/index with unknown rank at compile time.
        dim = 0
        yield OpDynamicInput(
            op_compile_input=OpSampleInput(
                op_input=ms.Tensor(shape=None, dtype=dtype),
                op_args=(dim, ms.Tensor(shape=None, dtype=ms.int64)),
                op_kwargs={},
                sample_name=f"{op_info.name}_dynamic_rank_compile_input",
            ),
            op_running_inputs=(
                OpSampleInput(
                    op_input=make_func(shape=(3,)),
                    op_args=(dim, make_tensor(shape=(2,), dtype=ms.int64, device=device, low=0, high=3)),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_rank_running_input",
                ),
                OpSampleInput(
                    op_input=make_func(shape=(2, 3)),
                    op_args=(dim, make_tensor(shape=(2, 3), dtype=ms.int64, device=device, low=0, high=2)),
                    op_kwargs={},
                    sample_name=f"{op_info.name}_dynamic_rank_running_input",
                ),
            ),
        )

# sample inputs functions for mindspore.ops.flash_attention_score
def flash_attention_score_ms(query, key, value, head_num, real_shift=None, drop_mask=None,
                             padding_mask=None, attn_mask=None, prefix=None,
                             actual_seq_qlen=None, actual_seq_kvlen=None, keep_prob=1.0,
                             scalar_value=1.0, pre_tokens=2147483647, next_tokens=2147483647,
                             inner_precise=0, input_layout='BSH', sparse_mode=0):
    """Wrapper for mindspore.ops.flash_attention_score."""
    return ms.ops.flash_attention_score(
        query, key, value, head_num, real_shift=real_shift, drop_mask=drop_mask,
        padding_mask=padding_mask, attn_mask=attn_mask, prefix=prefix,
        actual_seq_qlen=actual_seq_qlen, actual_seq_kvlen=actual_seq_kvlen,
        keep_prob=keep_prob, scalar_value=scalar_value, pre_tokens=pre_tokens,
        next_tokens=next_tokens, inner_precise=inner_precise,
        input_layout=input_layout, sparse_mode=sparse_mode
    )


def flash_attention_score_torch_ref(query, key, value, head_num, real_shift=None, drop_mask=None,
                                    padding_mask=None, attn_mask=None, prefix=None,
                                    actual_seq_qlen=None, actual_seq_kvlen=None, keep_prob=1.0,
                                    scalar_value=1.0, pre_tokens=2147483647, next_tokens=2147483647,
                                    inner_precise=0, input_layout='BSH', sparse_mode=0):
    """
    Reference implementation using torch_npu.npu_fusion_attention.
    
    Note: This requires torch_npu and NPU device. The function signature matches
    mindspore.ops.flash_attention_score for compatibility with the test framework.
    """
    try:
        import torch_npu
    except ImportError:
        # If torch_npu is not available, return None to skip reference comparison
        return None
    
    # Convert MindSpore tensors to PyTorch tensors if needed
    if hasattr(query, 'asnumpy'):
        query_pt = torch.tensor(query.asnumpy())
        key_pt = torch.tensor(key.asnumpy())
        value_pt = torch.tensor(value.asnumpy())
    else:
        query_pt = query if isinstance(query, torch.Tensor) else torch.tensor(query)
        key_pt = key if isinstance(key, torch.Tensor) else torch.tensor(key)
        value_pt = value if isinstance(value, torch.Tensor) else torch.tensor(value)
    
    # Convert to NPU device if available
    try:
        query_pt = query_pt.npu()
        key_pt = key_pt.npu()
        value_pt = value_pt.npu()
    except (AttributeError, RuntimeError):
        # NPU device not available, skip reference
        return None
    
    # Convert real_shift if provided
    if real_shift is not None:
        if hasattr(real_shift, 'asnumpy'):
            real_shift_pt = torch.tensor(real_shift.asnumpy()).npu()
        else:
            real_shift_pt = real_shift if isinstance(real_shift, torch.Tensor) else torch.tensor(real_shift)
            try:
                real_shift_pt = real_shift_pt.npu()
            except (AttributeError, RuntimeError):
                real_shift_pt = None
    else:
        real_shift_pt = None
    
    # Convert attn_mask if provided
    if attn_mask is not None:
        if hasattr(attn_mask, 'asnumpy'):
            attn_mask_pt = torch.tensor(attn_mask.asnumpy()).npu()
        else:
            attn_mask_pt = attn_mask if isinstance(attn_mask, torch.Tensor) else torch.tensor(attn_mask)
            try:
                attn_mask_pt = attn_mask_pt.npu()
            except (AttributeError, RuntimeError):
                attn_mask_pt = None
    else:
        attn_mask_pt = None
    
    # Set seed for deterministic results
    torch.npu.manual_seed(2)
    
    # Call torch_npu.npu_fusion_attention
    # Note: Parameter names differ slightly (pse vs real_shift, scale vs scalar_value, etc.)
    out = torch_npu.npu_fusion_attention(
        query_pt, key_pt, value_pt, head_num,
        pse=real_shift_pt,
        padding_mask=padding_mask,
        atten_mask=attn_mask_pt,
        scale=scalar_value,
        keep_prob=keep_prob,
        input_layout=input_layout,
        pre_tockens=pre_tokens,
        next_tockens=next_tokens,
        inner_precise=inner_precise,
        prefix=prefix,
        sparse_mode=sparse_mode,
        actual_seq_qlen=actual_seq_qlen,
        actual_seq_kvlen=actual_seq_kvlen
    )
    
    # Return the first output (attention output)
    result = out[0] if isinstance(out, (list, tuple)) else out
    
    # Convert back to numpy for comparison
    if hasattr(result, 'cpu'):
        return result.detach().cpu().numpy()
    return result


def basic_sample_inputs_flash_attention_score(op_info: OpInfo, dtype=None, device=None, **kwargs):
    """
    Generate basic sample inputs for mindspore.ops.flash_attention_score.
    Reference test cases from test_f_flash_attention_score.py.
    
    Args:
        op_info: OpInfo object.
        dtype: Data type of the tensors (float16 or bfloat16).
        device: Device of the tensors.
        kwargs: Additional keyword arguments.
    
    Returns:
        Generator of OpSampleInput objects.
    """
    if dtype not in (ms.float16, ms.bfloat16):
        return
    
    make_arg = functools.partial(make_tensor, device=device, dtype=dtype, low=-1.0, high=1.0)
    make_mask = functools.partial(make_tensor, device=device, dtype=ms.uint8, low=0, high=2)
    make_bool_mask = functools.partial(make_tensor, device=device, dtype=ms.bool_)
    
    # Case 1: Basic BSH layout, sparse_mode=0, no masks
    B, S1, S2, N1, N2, D = 1, 128, 128, 8, 8, 64
    H1, H2 = N1 * D, N2 * D
    query = make_arg((B, S1, H1))
    key = make_arg((B, S2, H2))
    value = make_arg((B, S2, H2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSH', 'sparse_mode': 0},
        op_name=op_info.name,
    )
    
    # Case 2: BSH layout with scalar_value
    query = make_arg((B, S1, H1))
    key = make_arg((B, S2, H2))
    value = make_arg((B, S2, H2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSH', 'scalar_value': 1.0 / (D ** 0.5), 'sparse_mode': 0},
        op_name=op_info.name,
    )
    
    # Case 3: BNSD layout, sparse_mode=0
    query = make_arg((B, N1, S1, D))
    key = make_arg((B, N2, S2, D))
    value = make_arg((B, N2, S2, D))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BNSD', 'sparse_mode': 0},
        op_name=op_info.name,
    )
    
    # Case 4: BNSD layout with attn_mask=None, sparse_mode=0
    query = make_arg((B, N1, S1, D))
    key = make_arg((B, N2, S2, D))
    value = make_arg((B, N2, S2, D))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BNSD', 'attn_mask': None, 'sparse_mode': 0, 'keep_prob': 0.8},
        op_name=op_info.name,
    )
    
    # Case 5: BNSD layout with attn_mask=None, sparse_mode=1
    query = make_arg((B, N1, S1, D))
    key = make_arg((B, N2, S2, D))
    value = make_arg((B, N2, S2, D))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BNSD', 'attn_mask': None, 'sparse_mode': 1, 'keep_prob': 1.0},
        op_name=op_info.name,
    )
    
    # Case 6: BSH layout, sparse_mode=1, with attn_mask
    B, S1, S2, N1, N2, D = 2, 16, 16, 4, 4, 32
    H1, H2 = N1 * D, N2 * D
    query = make_arg((B, S1, H1))
    key = make_arg((B, S2, H2))
    value = make_arg((B, S2, H2))
    attn_mask = make_mask((S1, S2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSH', 'attn_mask': attn_mask, 'sparse_mode': 1, 'keep_prob': 0.8},
        op_name=op_info.name,
    )
    
    # Case 7: BNSD layout, sparse_mode=1, with bool attn_mask
    query = make_arg((B, N1, S1, D))
    key = make_arg((B, N2, S2, D))
    value = make_arg((B, N2, S2, D))
    attn_mask = make_bool_mask((B, N1, S1, S2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BNSD', 'attn_mask': attn_mask, 'sparse_mode': 1, 'keep_prob': 0.8},
        op_name=op_info.name,
    )
    
    # Case 8: BSH layout, sparse_mode=4, with real_shift
    B, S1, S2, N1, N2, D = 2, 64, 64, 8, 8, 32
    H1, H2 = N1 * D, N2 * D
    query = make_arg((B, S1, H1))
    key = make_arg((B, S2, H2))
    value = make_arg((B, S2, H2))
    real_shift = make_arg((1, N1, S1, S2))
    attn_mask = make_mask((S1, S2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSH', 'real_shift': real_shift, 'attn_mask': attn_mask,
                   'sparse_mode': 4, 'keep_prob': 0.8, 'pre_tokens': 65536, 'next_tokens': 65536},
        op_name=op_info.name,
    )
    
    # Case 9: SBH layout, sparse_mode=1
    query = make_arg((S1, B, H1))
    key = make_arg((S2, B, H2))
    value = make_arg((S2, B, H2))
    attn_mask = make_mask((B, N1, S1, S2))
    real_shift = make_arg((B, N1, S1, S2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'SBH', 'attn_mask': attn_mask, 'real_shift': real_shift,
                   'sparse_mode': 1, 'keep_prob': 0.5},
        op_name=op_info.name,
    )
    
    # Case 10: BSND layout
    query = make_arg((B, S1, N1, D))
    key = make_arg((B, S2, N2, D))
    value = make_arg((B, S2, N2, D))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSND', 'sparse_mode': 0},
        op_name=op_info.name,
    )
    
    # Case 11: Edge case - large batch
    B, S1, S2, N1, N2, D = 8, 16, 16, 2, 2, 16
    H1, H2 = N1 * D, N2 * D
    query = make_arg((B, S1, H1))
    key = make_arg((B, S2, H2))
    value = make_arg((B, S2, H2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSH', 'sparse_mode': 0},
        op_name=op_info.name,
    )
    
    # Case 12: Edge case - N1 != N2 (GQA)
    B, S1, S2, N1, N2, D = 2, 32, 32, 8, 4, 64
    H1, H2 = N1 * D, N2 * D
    query = make_arg((B, S1, H1))
    key = make_arg((B, S2, H2))
    value = make_arg((B, S2, H2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BSH', 'sparse_mode': 0},
        op_name=op_info.name,
    )
    
    # Case 13: BNSD layout, sparse_mode=1, with different scalar_value
    B, S1, S2, N1, N2, D = 2, 16, 16, 4, 4, 32
    query = make_arg((B, N1, S1, D))
    key = make_arg((B, N2, S2, D))
    value = make_arg((B, N2, S2, D))
    attn_mask = make_bool_mask((S1, S2))
    yield OpSampleInput(
        op_input=query,
        op_args=(key, value, N1),
        op_kwargs={'input_layout': 'BNSD', 'attn_mask': attn_mask, 'sparse_mode': 1,
                   'scalar_value': 0.2, 'keep_prob': 0.8},
        op_name=op_info.name,
    )


def dynamic_sample_inputs_flash_attention_score(op_info: OpInfo, dtype=None, device=None, **kwargs):
    """
    Generate dynamic sample inputs for mindspore.ops.flash_attention_score.
    
    Args:
        op_info: OpInfo object.
        dtype: Data type of the tensors (float16 or bfloat16).
        device: Device of the tensors.
        kwargs: Additional keyword arguments.
    
    Returns:
        Generator of OpDynamicInput objects.
    """
    if dtype not in (ms.float16, ms.bfloat16):
        return
    
    make_arg = functools.partial(make_tensor, device=device, dtype=dtype, low=-1.0, high=1.0)
    
    # Dynamic shape: S1 dimension can be None at compile time
    B, N1, N2, D = 1, 8, 8, 64
    H1, H2 = N1 * D, N2 * D
    
    # Dynamic S1 with BSH layout
    yield OpDynamicInput(
        op_compile_input=OpSampleInput(
            op_input=ms.Tensor(shape=(B, None, H1), dtype=dtype),
            op_args=(
                ms.Tensor(shape=(B, None, H2), dtype=dtype),
                ms.Tensor(shape=(B, None, H2), dtype=dtype),
                N1
            ),
            op_kwargs={'input_layout': 'BSH'},
            op_name=f'{op_info.name}_dynamic_shape_compile_input',
        ),
        op_running_inputs=(
            OpSampleInput(
                op_input=make_arg((B, 128, H1)),
                op_args=(make_arg((B, 128, H2)), make_arg((B, 128, H2)), N1),
                op_kwargs={'input_layout': 'BSH'},
                op_name=f'{op_info.name}_dynamic_shape_running_input_128',
            ),
            OpSampleInput(
                op_input=make_arg((B, 256, H1)),
                op_args=(make_arg((B, 256, H2)), make_arg((B, 256, H2)), N1),
                op_kwargs={'input_layout': 'BSH'},
                op_name=f'{op_info.name}_dynamic_shape_running_input_256',
            ),
        ),
    )


# sample inputs functions for mint.nn.functional.interpolate
def _normalize_mode_and_ranks(mode: str):
    # Map the op_db mode to runtime interpolate mode and supported ranks
    if mode in ("nearest1d", "nearest2d", "nearest3d"):
        internal_mode = "nearest"
        ranks = {"nearest1d": [1], "nearest2d": [2], "nearest3d": [3]}[mode]
    else:
        internal_mode = mode
        ranks = {
            "nearest": [1, 2, 3],
            "linear": [1],
            "bilinear": [2],
            "bicubic": [2],
            "trilinear": [3],
        }[mode]
    return internal_mode, ranks


def basic_sample_inputs_mint_interpolate(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate basic sample inputs for mint.nn.functional.interpolate.
    Reference torch's sample_inputs_interpolate:
      - cover size and scale_factor usages
      - align_corners for linear-family: True/False/None; for nearest: None only
    '''
    mode = kwargs.get("mode")
    internal_mode, ranks = _normalize_mode_and_ranks(mode)

    if internal_mode in ("linear", "bilinear", "bicubic", "trilinear"):
        align_corners_options = (True, False, None)
    else:
        align_corners_options = (None,)

    N, C = 1, 1
    D = 2
    S_small = 2
    S_large = 3

    def shape_with_nc(side: int, rank: int):
        return tuple([N, C] + [side] * rank)

    make_arg = functools.partial(make_tensor, device=device, dtype=dtype, low=-1, high=1)

    for align_corners in align_corners_options:
        for rank in ranks:
            # Using size
            size_small = tuple([S_small] * rank)
            size_large = tuple([S_large] * rank)
            yield OpSampleInput(
                op_input=make_arg(shape_with_nc(D, rank)),
                op_args=(),
                op_kwargs={
                    "size": size_small,
                    "scale_factor": None,
                    "mode": internal_mode,
                    "align_corners": align_corners,
                    "recompute_scale_factor": None,
                },
                sample_name=op_info.name,
            )
            yield OpSampleInput(
                op_input=make_arg(shape_with_nc(D, rank)),
                op_args=(),
                op_kwargs={
                    "size": size_large,
                    "scale_factor": None,
                    "mode": internal_mode,
                    "align_corners": align_corners,
                    "recompute_scale_factor": None,
                },
                sample_name=op_info.name,
            )

            # Using scale_factor and varying recompute_scale_factor
            for recompute in (False, True):
                for scale in (1.7, 0.6):
                    yield OpSampleInput(
                        op_input=make_arg(shape_with_nc(D, rank)),
                        op_args=(),
                        op_kwargs={
                            "size": None,
                            "scale_factor": scale,
                            "mode": internal_mode,
                            "align_corners": align_corners,
                            "recompute_scale_factor": recompute,
                        },
                        sample_name=op_info.name,
                    )


def dynamic_sample_inputs_mint_interpolate(op_info: OpInfo, dtype=None, device=None, **kwargs):
    '''
    Generate dynamic sample inputs for mint.nn.functional.interpolate.
    Guideline based on upsample_forward_base inference:
      - exactly one of size or scale_factor must be provided
      - dynamic shape: spatial dims can be None at compile time
      - dynamic rank: compile with shape=None and run with specific ranks
    '''
    mode = kwargs.get("mode")
    internal_mode, ranks = _normalize_mode_and_ranks(mode)

    if internal_mode in ("linear", "bilinear", "bicubic", "trilinear"):
        dyn_align_corners = (True, False)
    else:
        dyn_align_corners = (None,)

    N, C = 1, 1
    D1 = 2
    D2 = 3
    S_target = 2

    make_func = functools.partial(make_tensor, dtype=dtype, device=device, low=-1, high=1)

    def nc_shape(rank: int, side: int):
        return tuple([N, C] + [side] * rank)

    if not kwargs.get("only_dynamic_rank", False):
        # Dynamic shape with size fixed at compile time
        for rank in ranks:
            size_tuple = tuple([S_target] * rank)
            for align_corners in dyn_align_corners:
                yield OpDynamicInput(
                    op_compile_input=OpSampleInput(
                        op_input=ms.Tensor(shape=tuple([N, C] + [None] * rank), dtype=dtype),
                        op_args=(),
                        op_kwargs={
                            "size": size_tuple,
                            "scale_factor": None,
                            "mode": internal_mode,
                            "align_corners": align_corners,
                            "recompute_scale_factor": None,
                        },
                        sample_name=f'{op_info.name}_dynamic_shape_compile_input_size_r{rank}',
                    ),
                    op_running_inputs=(
                        OpSampleInput(
                            op_input=make_func(shape=nc_shape(rank, D1)),
                            op_args=(),
                            op_kwargs={
                                "size": size_tuple,
                                "scale_factor": None,
                                "mode": internal_mode,
                                "align_corners": align_corners,
                                "recompute_scale_factor": None,
                            },
                            sample_name=f'{op_info.name}_dynamic_shape_running_input_size_r{rank}',
                        ),
                        OpSampleInput(
                            op_input=make_func(shape=nc_shape(rank, D2)),
                            op_args=(),
                            op_kwargs={
                                "size": size_tuple,
                                "scale_factor": None,
                                "mode": internal_mode,
                                "align_corners": align_corners,
                                "recompute_scale_factor": None,
                            },
                            sample_name=f'{op_info.name}_dynamic_shape_running_input_size_r{rank}',
                        ),
                    ),
                )

        # Dynamic shape with scale_factor fixed at compile time
        for rank in ranks:
            for align_corners in dyn_align_corners:
                for scale in (1.7, 0.6):
                    yield OpDynamicInput(
                        op_compile_input=OpSampleInput(
                            op_input=ms.Tensor(shape=tuple([N, C] + [None] * rank), dtype=dtype),
                            op_args=(),
                            op_kwargs={
                                "size": None,
                                "scale_factor": scale,
                                "mode": internal_mode,
                                "align_corners": align_corners,
                                "recompute_scale_factor": None,
                            },
                            sample_name=f'{op_info.name}_dynamic_shape_compile_input_scale_r{rank}',
                        ),
                        op_running_inputs=(
                            OpSampleInput(
                                op_input=make_func(shape=nc_shape(rank, D1)),
                                op_args=(),
                                op_kwargs={
                                    "size": None,
                                    "scale_factor": scale,
                                    "mode": internal_mode,
                                    "align_corners": align_corners,
                                    "recompute_scale_factor": None,
                                },
                                sample_name=f'{op_info.name}_dynamic_shape_running_input_scale_r{rank}',
                            ),
                            OpSampleInput(
                                op_input=make_func(shape=nc_shape(rank, D2)),
                                op_args=(),
                                op_kwargs={
                                    "size": None,
                                    "scale_factor": scale,
                                    "mode": internal_mode,
                                    "align_corners": align_corners,
                                    "recompute_scale_factor": None,
                                },
                                sample_name=f'{op_info.name}_dynamic_shape_running_input_scale_r{rank}',
                            ),
                        ),
                    )

    if not kwargs.get("only_dynamic_shape", False):
        # Dynamic rank with size specified
        for rank in ranks:
            size_tuple = tuple([S_target] * rank)
            align_corners = dyn_align_corners[0]
            yield OpDynamicInput(
                op_compile_input=OpSampleInput(
                    op_input=ms.Tensor(shape=None, dtype=dtype),
                    op_args=(),
                    op_kwargs={
                        "size": size_tuple,
                        "scale_factor": None,
                        "mode": internal_mode,
                        "align_corners": align_corners,
                        "recompute_scale_factor": None,
                    },
                    sample_name=f'{op_info.name}_dynamic_rank_compile_input_r{rank}',
                ),
                op_running_inputs=(
                    OpSampleInput(
                        op_input=make_func(shape=nc_shape(rank, D1)),
                        op_args=(),
                        op_kwargs={
                            "size": size_tuple,
                            "scale_factor": None,
                            "mode": internal_mode,
                            "align_corners": align_corners,
                            "recompute_scale_factor": None,
                        },
                        sample_name=f'{op_info.name}_dynamic_rank_running_input_r{rank}',
                    ),
                    OpSampleInput(
                        op_input=make_func(shape=nc_shape(rank, D2)),
                        op_args=(),
                        op_kwargs={
                            "size": size_tuple,
                            "scale_factor": None,
                            "mode": internal_mode,
                            "align_corners": align_corners,
                            "recompute_scale_factor": None,
                        },
                        sample_name=f'{op_info.name}_dynamic_rank_running_input_r{rank}',
                    ),
                ),
            )

# op database
op_db: Dict[str, OpInfo] = {
    'mint.add': BinaryOpInfo(
        name='mint.add',
        op=mint.add,
        op_func_without_kwargs=add_ext_func_grad_without_kwargs,
        ref=torch.add,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.add(op_args[0], alpha=op_kwargs.get('alpha', 1)),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if d != ms.bfloat16),
        dtypes_ascend910b=dtypes_as_torch,
        dtypes_cpu=tuple([d for d in dtypes_as_torch if d != ms.bfloat16 and d != ms.bool_] + list(dtypes_extra_uint)),
        dtypes_gpu=tuple([d for d in dtypes_as_torch if d != ms.bfloat16 and d != ms.bool_] + list(dtypes_extra_uint)),
        op_basic_reference_inputs_func=basic_sample_inputs_add_sub_ext,
        op_dynamic_inputs_func=dynamic_sample_inputs_add_sub_ext,
        op_error_inputs_func=error_inputs_add_sub_ext_func,
    ),
    'mint.sub': BinaryOpInfo(
        name='mint.sub',
        op=mint.sub,
        op_func_without_kwargs=sub_ext_func_grad_without_kwargs,
        ref=torch.sub,
        # tensor_variant is now a unused parameter, may be removed in the future
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.sub(op_args[0], alpha=op_kwargs.get('alpha', 1)),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if d != ms.bfloat16 and d != ms.bool_),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if d != ms.bool_),
        dtypes_cpu=tuple([d for d in dtypes_as_torch if d != ms.bfloat16 and d != ms.bool_] + list(dtypes_extra_uint)),
        dtypes_gpu=tuple([d for d in dtypes_as_torch if d != ms.bfloat16 and d != ms.bool_] + list(dtypes_extra_uint)),
        # On Ascend 910B, the bf16 results match PTA bitwise, but specified value has large deviation
        # when using random inputs, so we temporarily override the default loss value for bf16.
        default_loss_override={ms.bfloat16: 4e-2},
        op_basic_reference_inputs_func=basic_sample_inputs_add_sub_ext,
        op_dynamic_inputs_func=dynamic_sample_inputs_add_sub_ext,
        op_error_inputs_func=error_inputs_add_sub_ext_func,
    ),
    'mint.tanh': UnaryOpInfo(
        name='mint.tanh',
        op=mint.tanh,
        ref=torch.tanh,
        dtypes_ascend=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.bfloat16 and d != ms.float64)),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.float64)),
        #dtypes_cpu=tuple(d for d in dtypes_as_torch if (d.is_floating_point or d.is_complex) and d != ms.bfloat16),
        #dtypes_gpu=tuple(d for d in dtypes_as_torch if (d.is_floating_point or d.is_complex) and d != ms.bfloat16),
        dtypes_cpu=(),
        dtypes_gpu=(),
        default_loss_override={ms.float16: 1e-3, ms.float32: 1e-4},
        # tanh has precision problem when converting input from half(fp16) to float
        convert_half_to_float=False,
    ),
    'Tensor.tanh': UnaryOpInfo(
        name='Tensor.tanh',
        op=tensor_tanh_ms,
        ref=tensor_tanh_torch,
        dtypes_ascend=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.bfloat16 and d != ms.float64)),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.float64)),
        dtypes_cpu=(),
        dtypes_gpu=(),
        # tanh has precision problem when converting input from half(fp16) to float
        convert_half_to_float=False,
    ),
    'mint.nn.Tanh': UnaryOpInfo(
        name='mint.nn.Tanh',
        op=nn_tanh_ms,
        ref=nn_tanh_torch,
        dtypes_ascend=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.bfloat16 and d != ms.float64)),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.float64)),
        dtypes_cpu=(),
        dtypes_gpu=(),
        # tanh has precision problem when converting input from half(fp16) to float
        convert_half_to_float=False,
    ),
    'mint.nn.functional.selu': UnaryOpInfo(
        name='mint.nn.functional.selu',
        op=nn_functional_selu_ms,
        ref=nn_functional_selu_torch,
        dtypes_ascend=tuple([ms.float16, ms.float32]),
        dtypes_ascend910b=tuple([ms.float16, ms.float32, ms.bfloat16]),
        dtypes_cpu=(),
        dtypes_gpu=(),
        default_loss_override={ms.float16: 0.002},
    ),
    'mint.chunk': OpInfo(
        name='mint.chunk',
        op=mint.chunk,
        ref=torch.chunk,
        dtypes_ascend=tuple(d for d in dtypes_as_torch if d != ms.bfloat16),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=basic_sample_inputs_mint_chunk,
        op_extra_reference_inputs_func=extra_sample_inputs_mint_chunk,
        op_dynamic_inputs_func=dynamic_sample_inputs_mint_chunk, # mint.chunk limitedly supports dynamic cases
    ),
    'mint.gather': OpInfo(
        name='mint.gather',
        op=mint.gather,
        ref=torch.gather,
        dtypes_ascend=tuple(d for d in dtypes_as_torch if (not d.is_complex and d != ms.bfloat16)),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if not d.is_complex),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=basic_sample_inputs_mint_gather,
        op_extra_reference_inputs_func=extra_sample_inputs_mint_gather,
        op_dynamic_inputs_func=dynamic_sample_inputs_mint_gather,
    ),
    'mint.nn.functional.interpolate(mode="bilinear")': OpInfo(
        name='mint.nn.functional.interpolate(mode="bilinear")',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        # On Ascend 910A, the results match PTA bitwise, but the deviation vs torch_cpu is large,
        # thus it should be considered unavailable.
        dtypes_ascend=(),
        dtypes_ascend910b=(ms.float16, ms.float32),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="bilinear"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="bilinear"),
    ),
    'mint.nn.functional.interpolate(mode="trilinear")': OpInfo(
        name='mint.nn.functional.interpolate(mode="trilinear")',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        dtypes_ascend=(ms.float16, ms.float32, ms.float64),
        dtypes_ascend910b=(ms.float16, ms.float32, ms.float64),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="trilinear"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="trilinear"),
    ),
    'mint.nn.functional.interpolate(mode="bicubic")': OpInfo(
        name='mint.nn.functional.interpolate(mode="bicubic")',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        dtypes_ascend=(ms.float16, ms.float32),
        dtypes_ascend910b=(ms.float16, ms.float32),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="bicubic"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="bicubic"),
    ),
    'mint.nn.functional.interpolate(mode="linear")': OpInfo(
        name='mint.nn.functional.interpolate(mode="linear")',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        # On Ascend 910A, the results match PTA bitwise, but the deviation vs torch_cpu is large,
        # thus it should be considered unavailable.
        dtypes_ascend=(),
        dtypes_ascend910b=(ms.float16, ms.float32),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="linear"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="linear"),
    ),
    'mint.nn.functional.interpolate(mode="nearest")-1d': OpInfo(
        name='mint.nn.functional.interpolate(mode="nearest")-1d',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        dtypes_ascend=(ms.uint8, ms.float16, ms.float32, ms.float64),
        dtypes_ascend910b=(ms.uint8, ms.float16, ms.float32, ms.float64, ms.bfloat16),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="nearest1d"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="nearest1d"),
    ),
    'mint.nn.functional.interpolate(mode="nearest")-2d': OpInfo(
        name='mint.nn.functional.interpolate(mode="nearest")-2d',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        dtypes_ascend=(ms.uint8, ms.float16, ms.float32),
        dtypes_ascend910b=(ms.uint8, ms.float16, ms.float32, ms.bfloat16),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="nearest2d"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="nearest2d"),
    ),
    'mint.nn.functional.interpolate(mode="nearest")-3d': OpInfo(
        name='mint.nn.functional.interpolate(mode="nearest")-3d',
        op=mint.nn.functional.interpolate,
        ref=torch.nn.functional.interpolate,
        dtypes_ascend=(ms.float16, ms.float32, ms.float64),
        dtypes_ascend910b=(ms.float16, ms.float32, ms.float64),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=functools.partial(basic_sample_inputs_mint_interpolate, mode="nearest3d"),
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=functools.partial(dynamic_sample_inputs_mint_interpolate, mode="nearest3d"),
    ),
    'Tensor.eq': BinaryOpInfo(
        name='Tensor.eq',
        op=tensor_eq_ms,
        ref=tensor_eq_torch,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.eq(op_args[0]),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if d != ms.bfloat16),
        dtypes_ascend910b=dtypes_as_torch,
        dtypes_cpu=tuple(),
        dtypes_gpu=tuple(),
        is_differentiable=False,
        supports_left_python_scalar=False,
        supports_right_python_scalar=True,
        supports_both_python_scalar=False,
    ),
    'Tensor.greater_equal': BinaryOpInfo(
        name='Tensor.greater_equal',
        op=tensor_greater_equal_ms,
        ref=tensor_greater_equal_torch,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.greater_equal(op_args[0]),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if not d.is_complex and d != ms.bfloat16),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if not d.is_complex),
        dtypes_cpu=tuple(),
        dtypes_gpu=tuple(),
        is_differentiable=False,
        supports_left_python_scalar=False,
        supports_right_python_scalar=True,
        supports_both_python_scalar=False,
    ),
    'Tensor.greater': BinaryOpInfo(
        name='Tensor.greater',
        op=tensor_greater_ms,
        ref=tensor_greater_torch,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.greater(op_args[0]),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if not d.is_complex and d != ms.bfloat16),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if not d.is_complex),
        dtypes_cpu=tuple(),
        dtypes_gpu=tuple(),
        is_differentiable=False,
        supports_left_python_scalar=False,
        supports_right_python_scalar=True,
        supports_both_python_scalar=False,
    ),
    'Tensor.less_equal': BinaryOpInfo(
        name='Tensor.less_equal',
        op=tensor_less_equal_ms,
        ref=tensor_less_equal_torch,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.less_equal(op_args[0]),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if not d.is_complex  and d != ms.bfloat16),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if not d.is_complex),
        dtypes_cpu=tuple(),
        dtypes_gpu=tuple(),
        is_differentiable=False,
        supports_left_python_scalar=False,
        supports_right_python_scalar=True,
        supports_both_python_scalar=False,
    ),
    'Tensor.less': BinaryOpInfo(
        name='Tensor.less',
        op=tensor_less_ms,
        ref=tensor_less_torch,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.less(op_args[0]),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if not d.is_complex  and d != ms.bfloat16),
        dtypes_ascend910b=tuple(d for d in dtypes_as_torch if not d.is_complex),
        dtypes_cpu=tuple(),
        dtypes_gpu=tuple(),
        is_differentiable=False,
        supports_left_python_scalar=False,
        supports_right_python_scalar=True,
        supports_both_python_scalar=False,
    ),
    'Tensor.ne': BinaryOpInfo(
        name='Tensor.ne',
        op=tensor_ne_ms,
        ref=tensor_ne_torch,
        tensor_variant=lambda op_input, *op_args, **op_kwargs: op_input.ne(op_args[0]),
        dtypes_ascend=tuple(d for d in dtypes_as_torch if d != ms.bfloat16),
        dtypes_ascend910b=dtypes_as_torch,
        dtypes_cpu=tuple(),
        dtypes_gpu=tuple(),
        is_differentiable=False,
        supports_left_python_scalar=False,
        supports_right_python_scalar=True,
        supports_both_python_scalar=False,
    ),
    'mindspore.ops.flash_attention_score': OpInfo(
        name='mindspore.ops.flash_attention_score',
        op=flash_attention_score_ms,
        ref=None,  # FlashAttention is Ascend-specific, no direct PyTorch equivalent
        dtypes_ascend=(ms.float16, ms.bfloat16),
        dtypes_ascend910b=(ms.float16, ms.bfloat16),
        dtypes_cpu=(),
        dtypes_gpu=(),
        op_basic_reference_inputs_func=basic_sample_inputs_flash_attention_score,
        op_extra_reference_inputs_func=None,
        op_dynamic_inputs_func=dynamic_sample_inputs_flash_attention_score,
        is_differentiable=True,
        # FlashAttention may have different precision characteristics
        default_loss_override={ms.float16: 1e-2, ms.bfloat16: 1e-2},
    ),
}

all_op_db = list(op_db.keys())

binary_op_db = [
    'mint.add',
    'mint.sub',
    'Tensor.eq',
    'Tensor.greater_equal',
    'Tensor.greater',
    'Tensor.less_equal',
    'Tensor.less',
    'Tensor.ne',
]

unary_op_db = [
    'mint.tanh',
    'Tensor.tanh',
    'mint.nn.Tanh',
    'mint.nn.functional.selu'
]

other_op_db = [
    'mint.chunk',
    'mint.gather',
    'mint.nn.functional.interpolate(mode="bilinear")',
    'mint.nn.functional.interpolate(mode="trilinear")',
    'mint.nn.functional.interpolate(mode="bicubic")',
    'mint.nn.functional.interpolate(mode="linear")',
    'mint.nn.functional.interpolate(mode="nearest")-1d',
    'mint.nn.functional.interpolate(mode="nearest")-2d',
    'mint.nn.functional.interpolate(mode="nearest")-3d',
    'mindspore.ops.flash_attention_score',
]

def get_op_info(op_name: str, *, op_database: Optional[Dict[str, OpInfo]] = None) -> OpInfo:
    """Return `OpInfo` by name from the provided or default database."""
    if op_name not in all_op_db:
        raise ValueError(f"op name {op_name} not found in op database")
    op_database = op_db if op_database is None else op_database
    return op_database[op_name]
