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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/tensor_split_sections.h"
#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"

namespace mindspore::prim {
void CheckTensorSplitSectionsInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (IsDynamicRank(input_shape)) {
    return;
  }

  auto sections_opt = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  if (!sections_opt.has_value()) {
    MS_EXCEPTION(ValueError) << "For [TensorSplitSections], sections can't be anyvalue.";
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

BeginFunction(TensorSplitSections, input, sections, dim) {
  auto input_shape = Shape(input);
  auto input_rank = Rank(input);
  auto dim_condition = Less(dim, Value(0));
  auto dim_condition_t = [&]() { Return(ScalarAdd(dim, input_rank)); };
  auto dim_condition_f = [&]() { Return(dim); };
  auto dim_wrap = If(dim_condition, dim_condition_t, dim_condition_f, (dim, input_rank));

  auto dim_size = GetItem(input_shape, dim_wrap);
  auto min_split_size = ScalarFloorDiv(dim_size, sections);
  auto num_splits_one_extra = ScalarMod(dim_size, sections);
  auto start_idx = Value(0);
  auto sections_list = Call(Prim(MakeRange), Value(0), sections, Value(1));
  auto func = [&](const NodePtr &param, const NodePtr &elem) {
    auto start_idx_ = GetItem(param, Value(0));
    auto input_ = GetItem(param, Value(1));
    auto dim_ = GetItem(param, Value(2));
    auto min_split_size_ = GetItem(param, Value(3));
    auto num_splits_one_extra_ = GetItem(param, Value(4));
    auto condition_split = Call(Prim(Greater), num_splits_one_extra_, elem);
    auto condition_split_t = [&]() { Return(ScalarAdd(min_split_size_, Value(1))); };
    auto condition_split_f = [&]() { Return(min_split_size_); };
    auto split_size = If(condition_split, condition_split_t, condition_split_f, (min_split_size_));
    auto step_start_idx = ScalarAdd(start_idx_, split_size);
    auto sub_tensor = Call(Prim(SliceExt), input_, dim_, start_idx_, step_start_idx, Value(1));
    Return(Tuple(Tuple(step_start_idx, input_, dim_, min_split_size_, num_splits_one_extra_), sub_tensor));
  };
  auto res_wrap = Scan(func, Tuple(start_idx, input, dim_wrap, min_split_size, num_splits_one_extra), sections_list);
  auto res = GetItem(res_wrap, Value(1));
  Return(Call(Prim(ListToTuple), res));
}
EndFunction(TensorSplitSections)
}  // namespace mindspore::prim
