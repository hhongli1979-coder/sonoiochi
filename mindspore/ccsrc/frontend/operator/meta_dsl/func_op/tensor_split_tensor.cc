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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/tensor_split_tensor.h"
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
void CheckTensorSplitTensorInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (IsDynamicRank(input_shape)) {
    return;
  }
  const auto &indices_or_sections_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
  auto indices_or_sections_rank = SizeToLong(indices_or_sections_shape.size());
  if (indices_or_sections_rank == 0) {
    MS_EXCEPTION(ValueError) << "For [TensorSplit], indices_or_sections can't be a scalar in graph mode.";
  }

  auto dim_opt = GetScalarValue<int64_t>(input_args[kIndex2]->GetValue());
  if (!dim_opt.has_value()) {
    MS_EXCEPTION(ValueError) << "For [TensorSplitSections], dim can't ba anyvalue.";
  }
  auto dim = dim_opt.value();
  auto rank = SizeToLong(input_shape.size());
  if (dim < -rank || dim >= rank) {
    MS_EXCEPTION(ValueError) << "For [TensorSplit], dim should be in [" << -rank << ", " << rank << "), but got "
                             << dim;
  }
}

BeginFunction(TensorSplitTensor, input, indices_or_sections, dim) {
  auto indices_or_sections_shape = Shape(indices_or_sections);
  auto indices_or_sections_rank = Rank(indices_or_sections);
  auto condition_rank = Equal(indices_or_sections_rank, Value(0));
  auto condition_rank_t = [&]() {
    // MS_EXCEPTION(ValueError) << "indices_or_sections can't be a scalar.";
    auto sections_tuple = Call(Prim(TensorToTuple), indices_or_sections);
    auto sections = GetItem(sections_tuple, Value(0));
    Return(Call(Prim(TensorSplitSections), input, sections, dim));
  };
  auto condition_rank_f = [&]() {
    Return(Call(Prim(TensorSplitIndices), input, Call(Prim(TensorToTuple), indices_or_sections), dim));
  };
  Return(If(condition_rank, condition_rank_t, condition_rank_f,
            (indices_or_sections_rank, input, indices_or_sections, dim)));
}
EndFunction(TensorSplitTensor)
}  // namespace mindspore::prim
