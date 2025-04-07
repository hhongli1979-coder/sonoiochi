/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/tensor_split_indices.h"
#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"

namespace mindspore::prim {
void CheckTensorSplitIndicesInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (IsDynamicRank(input_shape)) {
    return;
  }

  auto dim_opt = GetScalarValue<int64_t>(input_args[kIndex2]->GetValue());
  if (!dim_opt.has_value()) {
    return;
  }
  auto dim = dim_opt.value();
  auto rank = SizeToLong(input_shape.size());
  if (dim < -rank || dim >= rank) {
    MS_EXCEPTION(ValueError) << "For [TensorSplit], dim should be in [" << -rank << ", " << rank << "), but got "
                             << dim;
  }
}

BeginFunction(TensorSplitIndices, input, indices, dim) {
  auto input_shape = Shape(input);
  auto input_rank = Rank(input);
  auto dim_condition = Less(dim, Value(0));
  auto dim_condition_t = [&]() { Return(ScalarAdd(dim, input_rank)); };
  auto dim_condition_f = [&]() { Return(dim); };
  auto dim_wrap = If(dim_condition, dim_condition_t, dim_condition_f, (dim, input_rank));
  auto dim_size = GetItem(input_shape, dim_wrap);

  auto indices_len = Call(Prim(SequenceLen), indices);
  auto indices_ = Call(Prim(SequenceAdd), indices, Tuple(dim_size));
  auto start_idx = Value(0);
  auto func_cal = [&](const NodePtr &param, const NodePtr &elem) {
    auto start_idx_ = GetItem(param, Value(0));
    auto input_ = GetItem(param, Value(1));
    auto dim_ = GetItem(param, Value(2));
    auto out = Call(Prim(SliceExt), input_, dim_, start_idx_, elem, Value(1));
    Return(Tuple(Tuple(elem, input_, dim_), out));
  };
  auto res_wrap = Scan(func_cal, Tuple(start_idx, input, dim_wrap), indices_);
  auto res = GetItem(res_wrap, Value(1));
  Return(res);
}
EndFunction(TensorSplitIndices)
}  // namespace mindspore::prim
