/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "kernel/ascend/pyboost/customize/matmul_ext.h"
#include <string>
#include <memory>
#include <algorithm>
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "kernel/common/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/auto_generate/matmul.h"
#include "kernel/ascend/pyboost/auto_generate/batch_mat_mul.h"
#include "kernel/ascend/pyboost/auto_generate/reshape.h"
#include "kernel/ascend/pyboost/auto_generate/broadcast_to.h"
#include "kernel/ascend/pyboost/auto_generate/contiguous.h"
#include "infer/ops_func_impl/matmul_ext.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

namespace {
size_t Rank(const BaseTensorPtr &x) { return x->shape_c().size(); }

ValueTuplePtr ShapeVectorToValueTuple(ShapeVector shape_vector) {
  std::vector<ValuePtr> shape_out_vector;
  std::transform(shape_vector.begin(), shape_vector.end(), std::back_inserter(shape_out_vector),
                 [](int64_t x) { return MakeValue(x); });
  return std::make_shared<ValueTuple>(shape_out_vector);
}

ValueTuplePtr ReduceTo3D(const ShapeVector &shape) {
  ShapeVector ret;
  int64_t dim0 = 1;
  for (size_t i = 0; i < shape.size() - kDim2; ++i) {
    dim0 *= shape[i];
  }
  ret.push_back(dim0);
  ret.push_back(shape[shape.size() - kDim2]);
  ret.push_back(shape[shape.size() - kDim1]);
  return ShapeVectorToValueTuple(ret);
}
}  // namespace
void MatMulExtAscendCustomize(const std::shared_ptr<OpRunner> &op, const BaseTensorPtr &input_tensor,
                              const BaseTensorPtr &mat2_tensor) {
  MS_LOG(DEBUG) << "Call start";

  auto device_context = op->device_context();

  // convert input_tensor into input, input is a BaseTensorPtr
  BaseTensorPtr input = input_tensor;
  BaseTensorPtr other = mat2_tensor;

  auto input_rank = input->shape().size();
  auto other_rank = other->shape().size();

  auto batch_matmul = CREATE_PYBOOST_OP(BatchMatMul, device_context->device_context_key_.device_name_);
  auto reshape = CREATE_PYBOOST_OP(Reshape, device_context->device_context_key_.device_name_);


  if (input_rank == kDim2 && other_rank == kDim2) {
    auto matmul = CREATE_PYBOOST_OP(MatMul, device_context->device_context_key_.device_name_);
    matmul->Call(input, other, std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(false));
    op->set_outputs(matmul->outputs());
    return;
  }

  const ShapeVector &shape1_orig = input->shape();
  const ShapeVector &shape2_orig = other->shape();
  bool transpose_b = other_rank == 1;

  ShapeVector shape_backbone = ops::CheckMatMulShapes(shape1_orig, shape2_orig);
  ShapeVector shape_out = ops::InferShapeRem(shape_backbone, shape1_orig, shape2_orig, transpose_b);

  BaseTensorPtr res;
  if (Rank(other) == kDim2) {
    if (Rank(input) > kDim2) {
      int64_t new_shape_dim0 = 1;
      for (size_t i = 0; i < shape1_orig.size() - 1; ++i) {
        new_shape_dim0 *= shape1_orig[i];
      }
      std::vector<ValuePtr> new_shape_vector = {MakeValue(new_shape_dim0), MakeValue(shape1_orig.back())};
      input = reshape->Call(input, std::make_shared<ValueTuple>(new_shape_vector));
    }
    auto matmul = CREATE_PYBOOST_OP(MatMul, device_context->device_context_key_.device_name_);
    res = matmul->Call(input, other, std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(transpose_b));
  } else {
    ShapeVector shape1_aligned = input->shape();
    ShapeVector shape2_aligned = other->shape();

    ShapeVector shape_cur1(shape1_aligned.begin(), shape1_aligned.end() - kDim2);
    ShapeVector shape_cur2(shape2_aligned.begin(), shape2_aligned.end() - kDim2);

    auto broadcast_to = CREATE_PYBOOST_OP(BroadcastTo, device_context->device_context_key_.device_name_);
    if (shape_cur1 != shape_backbone) {
      input = broadcast_to->Call(input,
                                 ShapeVectorToValueTuple(ops::GetMatMulExtBroadcastShape(shape_backbone, shape1_orig)));
    }

    if (shape_cur2 != shape_backbone) {
      other = broadcast_to->Call(other,
                                 ShapeVectorToValueTuple(ops::GetMatMulExtBroadcastShape(shape_backbone, shape2_orig)));
    }

    input = reshape->Call(input, ReduceTo3D(input->shape()));
    other = reshape->Call(other, ReduceTo3D(other->shape()));

    res = batch_matmul->Call(input, other, std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(transpose_b));
  }
  reshape->Call(res, ShapeVectorToValueTuple(shape_out));
  op->set_outputs(reshape->outputs());
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
