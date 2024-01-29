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

#include "plugin/device/gpu/kernel/pyboost/customize/matmul_ext.h"
#include <string>
#include <memory>
#include <algorithm>
#include "ops/auto_generate/gen_ops_primitive.h"
#include "kernel/pyboost/py_boost_utils.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/matmul.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/batch_matmul.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/reshape.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/expand_dims.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/tile.h"
#include "plugin/device/gpu/kernel/pyboost/auto_generate/contiguous.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
size_t Rank(const TensorPtr &x) { return x->shape_c().size(); }

ShapeVector CheckMatMulShapes(const ShapeVector &shape1, const ShapeVector &shape2) {
  ShapeVector shape_out;

  size_t max_len = std::max(shape1.size() - 2, shape2.size() - 2);

  for (size_t i = 0; i < max_len; ++i) {
    size_t dim1 = i < shape1.size() - 2 ? shape1[i] : 1;
    size_t dim2 = i < shape2.size() - 2 ? shape2[i] : 1;
    if (dim1 != 1 && dim2 != 1 && dim1 != dim2) {
      throw std::runtime_error("Shape mismatch for broadcasting.");
    }
    shape_out.push_back(std::max(dim1, dim2));
  }

  return shape_out;
}

ShapeVector InferShapeRem(const ShapeVector &shape_backbone, const ShapeVector &shape1, const ShapeVector &shape2,
                          int ndim1, int ndim2, bool transpose_b) {
  ShapeVector shape_rem(shape_backbone);
  if (ndim1 >= 2) {
    shape_rem.push_back(shape1[ndim1 - 2]);
  }
  if (transpose_b) {
    if (ndim2 >= 2) {
      shape_rem.push_back(shape2[ndim2 - 2]);
    }
  } else {
    if (ndim2 >= 1) {
      shape_rem.push_back(shape2.back());
    }
  }
  return shape_rem;
}

TensorPtr Expand(TensorPtr &tensor, size_t ndim, DeviceContext *device_context) {
  while (Rank(tensor) < ndim) {
    auto expand_dims = CREATE_PYBOOST_OP(ExpandDims, device_context->device_context_key_.device_name_);
    expand_dims->set_primitive(prim::kPrimExpandDims);
    tensor = expand_dims->Call(tensor, std::make_shared<Int64Imm>(0));
  }
  return tensor;
}

ValueTuplePtr ShapeVectorToValueTuple(ShapeVector shape_vector) {
  std::vector<ValuePtr> shape_out_vector;
  std::transform(shape_vector.begin(), shape_vector.end(), std::back_inserter(shape_out_vector),
                 [](int64_t x) { return MakeValue(x); });
  return std::make_shared<ValueTuple>(shape_out_vector);
}

ValueTuplePtr TileSize(ShapeVector shape, ShapeVector out_shape, int ndim) {
  ShapeVector size(ndim, 1);

  for (size_t idx = 0; idx < std::min(shape.size(), out_shape.size()); ++idx) {
    if (shape[idx] != out_shape[idx]) {
      size[idx] = out_shape[idx];
    }
  }

  return ShapeVectorToValueTuple(size);
}

TensorPtr BroadcastTo(TensorPtr x, ShapeVector shape_cur, ShapeVector shape_to, int ndim_to,
                      DeviceContext *device_context) {
  auto tile = CREATE_PYBOOST_OP(Tile, device_context->device_context_key_.device_name_);
  tile->set_primitive(prim::kPrimTile);

  auto size = TileSize(shape_cur, shape_to, ndim_to);
  return tile->Call(x, size);
}

}  // namespace
void MatMulExtGPUCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &input_tensor,
                           const TensorPtr &mat2_tensor) {
  MS_LOG(DEBUG) << "Call start";

  auto device_context = op->device_context();

  auto input = input_tensor;
  auto other = mat2_tensor;

  auto input_rank = input->shape().size();
  auto other_rank = other->shape().size();

  auto matmul = CREATE_PYBOOST_OP(MatMul, device_context->device_context_key_.device_name_);
  matmul->set_primitive(prim::kPrimMatMul);

  auto batch_matmul = CREATE_PYBOOST_OP(BatchMatMul, device_context->device_context_key_.device_name_);
  batch_matmul->set_primitive(prim::kPrimBatchMatMul);

  auto reshape_1 = CREATE_PYBOOST_OP(Reshape, device_context->device_context_key_.device_name_);
  reshape_1->set_primitive(prim::kPrimReshape);

  auto reshape_2 = CREATE_PYBOOST_OP(Reshape, device_context->device_context_key_.device_name_);
  reshape_2->set_primitive(prim::kPrimReshape);

  auto contiguous_1 = CREATE_PYBOOST_OP(Contiguous, device_context->device_context_key_.device_name_);
  contiguous_1->set_primitive(prim::kPrimContiguous);

  auto contiguous_2 = CREATE_PYBOOST_OP(Contiguous, device_context->device_context_key_.device_name_);
  contiguous_2->set_primitive(prim::kPrimContiguous);

  if (input_rank == 2 && other_rank == 2) {
    matmul->Call(input, other, std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(false));

    op->set_input_abs({input_tensor->ToAbstract(), mat2_tensor->ToAbstract()});
    op->set_output_abs(matmul->output_abs());
    op->set_outputs(matmul->outputs());
    MS_LOG(DEBUG) << "Launch end"
                  << "2D";
    return;
  }

  ShapeVector shape1_orig = input->shape();
  ShapeVector shape2_orig = other->shape();
  bool transpose_b = other_rank == 1;

  ShapeVector shape_backbone = CheckMatMulShapes(shape1_orig, shape2_orig);
  ShapeVector shape_out = InferShapeRem(shape_backbone, shape1_orig, shape2_orig, input_rank, other_rank, transpose_b);

  input = Expand(input, 2, device_context);
  other = Expand(other, 2, device_context);

  TensorPtr res;
  if (Rank(other) == 2) {
    if (Rank(input) > 2) {
      int64_t new_shape_dim0 = 1;
      for (size_t i = 0; i < shape1_orig.size() - 1; ++i) {
        new_shape_dim0 *= shape1_orig[i];
      }
      std::vector<ValuePtr> new_shape_vector = {MakeValue(new_shape_dim0), MakeValue(shape1_orig.back())};
      input = contiguous_1->Call(reshape_1->Call(input, std::make_shared<ValueTuple>(new_shape_vector)));
    }
    res = matmul->Call(input, other, std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(transpose_b));
  } else {
    int ndim_aligned = std::max(input_rank, other_rank);
    input = Expand(input, ndim_aligned, device_context);
    other = Expand(other, ndim_aligned, device_context);

    ShapeVector shape1_aligned = input->shape();
    ShapeVector shape2_aligned = other->shape();

    ShapeVector shape_cur1(shape1_aligned.begin(), shape1_aligned.end() - 2);
    ShapeVector shape_cur2(shape2_aligned.begin(), shape2_aligned.end() - 2);

    input = BroadcastTo(input, shape_cur1, shape_backbone, ndim_aligned, device_context);
    other = BroadcastTo(other, shape_cur2, shape_backbone, ndim_aligned, device_context);

    res = batch_matmul->Call(input, other, std::make_shared<BoolImm>(false), std::make_shared<BoolImm>(transpose_b));
  }
  contiguous_2->Call(reshape_2->Call(res, ShapeVectorToValueTuple(shape_out)));
  op->set_input_abs({input_tensor->ToAbstract(), mat2_tensor->ToAbstract()});
  op->set_output_abs(contiguous_2->output_abs());
  op->set_outputs(contiguous_2->outputs());
  MS_LOG(DEBUG) << "Launch end"
                << "nD";
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
