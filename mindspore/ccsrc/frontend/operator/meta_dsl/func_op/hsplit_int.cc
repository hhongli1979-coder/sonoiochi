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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/hsplit_int.h"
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
void CheckHsplitIntInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  if (IsDynamicRank(input_shape)) {
    return;
  }

  auto rank = SizeToLong(input_shape.size());
  if (rank <= 0) {
    MS_EXCEPTION(ValueError) << "For [HsplitInt], input should be at least 1-D, but got " << rank << "-D.";
  }

  if (IsDynamicShape(input_shape)) {
    return;
  }

  auto dim = rank == 1 ? 0 : 1;
  auto sections_opt = GetScalarValue<int64_t>(input_args[kIndex1]->GetValue());
  if (sections_opt.has_value()) {
    auto sections = sections_opt.value();
    if (sections <= 0 || input_shape[dim] % sections != 0) {
      MS_EXCEPTION(ValueError) << "For [Hsplit], it attempted to split along dimension " << dim
                               << ", but the size of the dimension " << input_shape[dim]
                               << " is not divisible by the number of sections " << sections;
    }
  }
}

BeginFunction(HsplitInt, input, indices_or_sections) {
  auto input_rank = Rank(input);
  auto cond_dim = Equal(input_rank, Value(1));
  auto cond_dim_t = [&]() { Return(Value(0)); };
  auto cond_dim_f = [&]() { Return(Value(1)); };
  auto dim = If(cond_dim, cond_dim_t, cond_dim_f, ());
  auto res = Call(Prim(TensorSplitSections), input, indices_or_sections, dim);
  Return(res);
}
EndFunction(HsplitInt)
}  // namespace mindspore::prim
