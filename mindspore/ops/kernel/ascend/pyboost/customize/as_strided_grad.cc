/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kernel/ascend/pyboost/auto_generate/as_strided_grad.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "runtime/hardware/device_context_manager.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

#include "kernel/common/pyboost/auto_generate/reshape.h"
#include "kernel/common/pyboost/auto_generate/view.h"
// #include "kernel/common/pyboost/auto_generate/squeeze.h"  // 待合入
#include "kernel/ascend/pyboost/auto_generate/sum_ext.h"
#include "kernel/ascend/pyboost/auto_generate/arange.h"
#include "kernel/ascend/pyboost/auto_generate/zeros.h" 
#include "kernel/ascend/pyboost/auto_generate/index_add_ext.h" 
#include "kernel/ascend/pyboost/auto_generate/as_strided.h"
#include "kernel/ascend/pyboost/auto_generate/copy_ext.h"
#include "kernel/ascend/pyboost/auto_generate/zeros_like_ext.h"
#include "kernel/ascend/pyboost/auto_generate/div.h"
#include "kernel/ascend/pyboost/auto_generate/ones.h"
#include "kernel/ascend/pyboost/auto_generate/broadcast_to.h"
// #include "kernel/ascend/pyboost/auto_generate/Ones.h"
#include "kernel/common/pyboost/pyboost_utils.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
int64_t GetMindStorageSize(std::vector<int64_t> sizes, std::vector<int64_t> strides, int64_t storage_offset) {
  int64_t storage_size = storage_offset + 1;
  auto rank = sizes.size();
  for (size_t i = 0; i < rank; ++i) {
    const auto &size_i = sizes[i];
    if (size_i == 0) {
      return storage_offset;
    }
    storage_size += (size_i - 1) * strides[i];
  }
  return storage_size;
}

/**
 * @brief To judge whether there may be memory overlap in as strided operator.
 *        Considering performing efficiency, is hard to judge overlap in view accurately.
 *
 *        1. Sort the strides and shape by stride ascending order.
 *        2. Traverse from left to right, it may be overlap if there exist a stride value less or equal then the maximum
 * index.
 *        3. It never overlap when all strides value larger then the corresponding maximum index.
 *
 * @param shapes Shapes of corresponding dims.
 * @param strides Strides of corresponding dims.
 * @return true: maybe overlap, false: never overlap.
 */
bool MaybeOverlapMemory(std::vector<int64_t> shapes, std::vector<int64_t> strides) {
  if (!shapes.empty()) {
    std::vector<int64_t> index_sort(shapes.size());
    std::iota(index_sort.begin(), index_sort.end(), 0);
    std::sort(index_sort.begin(), index_sort.end(),
              [&](std::size_t i, std::size_t j) { return strides[i] < strides[j]; });
    int64_t max_index = 0;
    for (auto i : index_sort) {
      const auto &stride = strides[i];
      if (stride <= max_index) {
        return true;
      }
      max_index += stride * (shapes[i] - 1);
    }
  }
  return false;
}

tensor::BaseTensorPtr AsStridedGradAscendCustomize(const std::shared_ptr<OpRunner> &op,
                                                   const BaseTensorPtr &input_tensor, const ValueTuplePtr &size,
                                                   const ValueTuplePtr &stride,
                                                   const std::optional<Int64ImmPtr> &storage_offset,
                                                   const BaseTensorPtr &output_tensor,
                                                   const BaseTensorPtr &dout_tensor) {
  MS_LOG(DEBUG) << op_name() << " call start";
  auto device_context = op->device_context();
  const auto &device_name = device_context->device_context_key_.device_name_;
  MS_EXCEPTION_IF_NULL(input_tensor);
  auto input_dtype_id = input_tensor->dtype()->type_id();
  auto input_dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(input_dtype_id));
  MS_LOG(ERROR) << "DEBUG_SLS input_dtype: " << input_dtype;
  const auto &input_shapes = input_tensor->shape();
  MS_LOG(ERROR) << "DEBUG_SLS input_shapes: " << input_shapes;
  auto axis = std::make_shared<Int64Imm>(0);
  auto alpha = std::make_shared<Int64Imm>(1);

  MS_EXCEPTION_IF_NULL(output_tensor);
  MS_EXCEPTION_IF_NULL(output_tensor->storage_info());
  auto output_storage_offset = output_tensor->storage_info()->storage_offset;
  // Todo：不应该是传入的storage_offset与 input 进行判断吗 来判断吗？
  auto input_storage_offset =
    input_tensor->storage_info() == nullptr ? 0 : output_tensor->storage_info()->storage_offset;
  
  auto common_zeros_op = CREATE_PYBOOST_OP(Zeros, device_name);
  auto input_zeros = common_zeros_op->Call(std::make_shared<ValueTuple>(std::vector<ValuePtr>(input_shapes))
                                ,input_dtype);
  // grad 和 output  rank 一致？一致 grad 使用 output.shape
  auto grad_rank = output_tensor->storage_info()->shape.size();
  std::vector<int64_t> out_shape, out_strides;
  out_shape.reserve(grad_rank);
  out_strides.reserve(grad_rank);
  const auto &shape = output_tensor->storage_info()->shape;
  const auto &strides = output_tensor->storage_info()->strides;
  for (int64_t i = grad_rank - 1; i >= 0; i--) {
    int64_t axis_size = shape[i];
    int64_t stride = strides[i];
    if (axis_size == 0) {
      // TODO 需要处理input置为 0
      op->set_outputs({input_zeros});
      return op->output(0);
    } else if (axis_size == 1) {
      // TODO 适配时，可以使用 view 算子来代替
      // auto squeeze_op = CREATE_PYBOOST_OP(Squeeze, device_name);
      // dout_tensor =
      //   squeeze_op->Call(dout_tensor, std::make_shared<ValueTuple>(std::vector<ValuePtr>({std::make_shared<Int64Imm>(i)})));
      // 
      auto squeeze_op = CREATE_PYBOOST_OP(View, device_name);
      
      std::vector<ValuePtr> view_shape;
      int64_t v_index = grad_rank - 1;;
      for (int64_t j = grad_rank - 1; j >= 0; j--){
        if shape[j] != 1{
          view_shape[v_index--] = MakeValue(static_cast<int64_t>(shape[j]));
        }
      }
      MS_LOG(ERROR) << "DEBUG_SLS view_shape: " << view_shape;
      dout_tensor =
        squeeze_op->Call(dout_tensor, std::make_shared<ValueTuple>(view_shape));

    } else if (stride == 0) {
      auto reduce_sum_op = CREATE_PYBOOST_OP(SumExt, device_name);
      const auto axis_tuple = std::make_shared<ValueTuple>(std::vector<ValuePtr>({std::make_shared<Int64Imm>(i)}));
      const auto keepdim = std::make_shared<BoolImm>(false);
      dout_tensor = reduce_sum_op->Call(dout_tensor, axis_tuple, keepdim, input_dtype);
    } else {
      out_shape.insert(out_shape.begin(), axis_size);
      out_strides.insert(out_strides.begin(), stride);
    }
  }
  // The result of as strided operator maybe overlap.
  auto output_maybe_overlap = MaybeOverlapMemory(out_shape, out_strides);

  auto input_rank = input_tensor->storage_info() == nullptr ? output_tensor->storage_info()->ori_shape.size()
                                                            : input_tensor->storage_info()->shape.size();
  auto input_shape = input_tensor->storage_info() == nullptr ? output_tensor->storage_info()->ori_shape
                                                             : input_tensor->storage_info()->shape;
  auto input_strides = input_tensor->storage_info() == nullptr ? output_tensor->storage_info()->ori_strides
                                                               : input_tensor->storage_info()->strides;
  std::vector<int64_t> simplify_input_shape, simplify_input_strides;
  simplify_input_shape.reserve(input_rank);
  simplify_input_strides.reserve(input_rank);
  for (int64_t i = input_rank - 1; i >= 0; i--) {
    const auto &axis_size = input_shape[i];
    const auto &stride = input_strides[i];
    if (axis_size == 0) {
      // TODO 需要处理input置为 0
      op->set_outputs({input_zeros});
      return op->output(0);
    } else if (axis_size != 1) {
      simplify_input_shape.insert(simplify_input_shape.begin(), axis_size);
      simplify_input_strides.insert(simplify_input_strides.begin(), stride);
    }
  }
  // The input of as strided maybe an overlap view.
  auto input_maybe_overlap = MaybeOverlapMemory(simplify_input_shape, simplify_input_strides);

  auto shared_offset = std::min(output_storage_offset, input_storage_offset);
  int64_t input_effective_offset = input_storage_offset - shared_offset;
  int64_t output_effective_offset = output_storage_offset - shared_offset;
  int64_t input_min_storage = GetMindStorageSize(simplify_input_shape, simplify_input_strides, input_effective_offset);
  int64_t output_min_storage = GetMindStorageSize(out_shape, out_strides, output_effective_offset);
  auto base_size = std::max(input_min_storage, output_min_storage);
  std::vector<int64_t> storage_shape{base_size};

  auto zeros_op = CREATE_PYBOOST_OP(Zeros, device_name);
  auto storage = zeros_op->Call(std::make_shared<ValueTuple>(std::vector<ValuePtr>(storage_shape))
                                , input_dtype);

  // Index array can be used in both input overlap and output overlap scene.
  BaseTensorPtr flatten_full_indices;
  if (output_maybe_overlap || input_maybe_overlap) {
    auto start = std::make_shared<Int64Imm>(0);
    auto end = std::make_shared<Int64Imm>(base_size);
    auto step = std::make_shared<Int64Imm>(1);
    auto dtype = std::make_shared<Int64Imm>(static_cast<int64_t>(TypeId::kNumberTypeInt64));
    auto arange_op = CREATE_PYBOOST_OP(Arange, device_name);
    flatten_full_indices = arange_op->Call(start, end, step, dtype);
  }


  // For output overlap, all change to view should be accumulated to the base tensor.
  if (output_maybe_overlap) {
    // asStrided
    auto out_as_strided_op = CREATE_PYBOOST_OP(AsStrided, device_name);
    auto output_indices = out_as_strided_op->Call(flatten_full_indices, 
                    std::make_shared<ValueTuple>(std::vector<ValuePtr>(out_shape)),
                    std::make_shared<ValueTuple>(std::vector<ValuePtr>(out_strides)),
                    std::make_shared<Int64Imm>(output_effective_offset)
                    );

    // Todo：先用 indexaddext（非原地更新算子）
    // reshape
    auto pre_reshape_op = CREATE_PYBOOST_OP(Reshape, device_name);
    auto index = pre_reshape_op->Call(
      output_indices, std::make_shared<ValueTuple>(std::vector<ValuePtr>({std::make_shared<Int64Imm>(-1)})));

    auto reshape_op = CREATE_PYBOOST_OP(Reshape, device_name);
    auto source =
      reshape_op->Call(dout_tensor, std::make_shared<ValueTuple>(std::vector<ValuePtr>({std::make_shared<Int64Imm>(-1)})));

    auto index_add_ext_op = CREATE_PYBOOST_OP(IndexAddExt, device_name);
    storage = index_add_ext_op->Call(storage, index, source, axis, alpha);

  } else {
    auto as_strided_op = CREATE_PYBOOST_OP(AsStrided, device_name);
    auto view_output =
      as_strided_op->Call(storage, 
                    std::make_shared<ValueTuple>(std::vector<ValuePtr>(out_shape)),
                    std::make_shared<ValueTuple>(std::vector<ValuePtr>(out_strides)),
                    std::make_shared<Int64Imm>(output_effective_offset)
                    );

    auto view_copy_ext_op = CREATE_PYBOOST_OP(CopyExt, device_name);
    view_copy_ext_op->Call(view_output, dout_tensor);
  }

  // For input overlap, all change to base tensor should be dived by count.
  if (input_maybe_overlap) {
    auto zeros_list_ext_op = CREATE_PYBOOST_OP(ZerosLikeExt, device_name);
    auto count = zeros_list_ext_op->Call(storage, std::make_shared<Int64Imm>(static_cast<int64_t>(TypeId::kNumberTypeFloat32)));

    auto inp_as_strided_op = CREATE_PYBOOST_OP(AsStrided, device_name);
    auto input_indices = as_strided_op->Call(flatten_full_indices, Value(simplify_input_shape),
                                             Value(simplify_input_strides), Value(input_effective_offset));
    auto inp_reshape_op = CREATE_PYBOOST_OP(Reshape, device_name);
    auto flatten_input_indices = inp_reshape_op->Call(
      input_indices, std::make_shared<ValueTuple>(std::vector<ValuePtr>({std::make_shared<Int64Imm>(-1)})));

    ShapeVector one_shape{1};
    auto ones_op = CREATE_PYBOOST_OP(Ones, device_name);
    auto one_shape_basetensor = ones_op->Call(Value<ShapeVector>(one_shape), input_dtype);

    const auto broadcast_to_op = CREATE_PYBOOST_OP(BroadcastTo, device_name);
    auto source = broadcast_to_op->Call(one_shape_basetensor, flatten_input_indices);

    auto inp_index_add_ext_op = CREATE_PYBOOST_OP(IndexAddExt, device_name);
    count = inp_index_add_ext_op->Call(count, flatten_input_indices, source, axis, alpha);

    auto inp_div_op = CREATE_PYBOOST_OP(Div, device_name);
    storage = inp_div_op->Call(storage, count);
  }
  auto inp_g_as_strided_op = CREATE_PYBOOST_OP(AsStrided, device_name);
  auto input_grad =
    inp_g_as_strided_op->Call(storage, Value(input_shape), Value(input_strides), Value(input_effective_offset));
  op->set_outputs({input_grad});
  return op->output(0);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
