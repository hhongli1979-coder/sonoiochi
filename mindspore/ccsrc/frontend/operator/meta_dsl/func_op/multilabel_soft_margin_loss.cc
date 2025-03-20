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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/multilabel_soft_margin_loss.h"
#include "ir/dtype/type.h"
#include "mindapi/base/types.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_n.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"

namespace mindspore::prim {
void CheckMultilabelSoftMarginLossInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  const auto &target_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
  const auto reduction = input_args[kIndex3];
  if (IsDynamicRank(input_shape) || IsDynamicRank(target_shape) || IsDynamicShape(input_shape) ||
      IsDynamicShape(target_shape)) {
    return;
  }

  if (input_shape.size() != target_shape.size()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << ", shape of inputs should be the same, but get shape of input[0] : " << input_shape
                             << " , shape of input[1] : " << target_shape << " .";
  }

  // broadcast
  for (size_t idx = 0; idx < input_shape.size(); ++idx) {
    if (input_shape[idx] != target_shape[idx] && target_shape[idx] != 1) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << ", shape of inputs should be the same, but get shape of input[0] : " << input_shape
                               << " , shape of input[1] : " << target_shape << " .";
    }
  }
}

BeginFunction(MultilabelSoftMarginLoss, input, target, weight, reduction) {
  auto left_part = Call(Prim(Mul), target, GetItem(Call(Prim(LogSigmoid), input), Value(0)));
  auto rsubs_out = Call(Prim(Rsubs), target, Value(1.0), Value(1.0));
  auto right_part = Call(Prim(Mul), rsubs_out, GetItem(Call(Prim(LogSigmoid), Call(Prim(Neg), input)), Value(0)));
  auto out = Call(Prim(Neg), Call(Prim(Add), left_part, right_part));

  auto weight_has_value_branch = [&]() { Return(Call(Prim(Mul), out, weight)); };
  auto weigt_none_branch = [&]() { Return(out); };

  auto loss = If(IsNone(weight), weigt_none_branch, weight_has_value_branch, (out, weight));
  auto input_shape = Shape(input);
  auto input_rank = Rank(input);
  auto class_dim = ScalarSub(input_rank, Value(1));
  auto C = GetItem(input_shape, class_dim);
  loss = Call(Prim(Divs), Call(Prim(SumExt), loss, Tuple(class_dim), Value(false), Value(kNone)), C);

  auto reduction_mean_branch = [&]() {
    auto reduce_dim = Call(Prim(Arange), Value(0), class_dim, Value(1), Value(kNone));
    auto mean_loss = Call(Prim(MeanExt), loss, reduce_dim, Value(false), Value(kNone));
    Return(mean_loss);
  };

  auto reduction_sum_branch = [&]() {
    auto reduce_dim = Call(Prim(Arange), Value(0), class_dim, Value(1), Value(kNone));
    auto sum_loss = Call(Prim(SumExt), loss, reduce_dim, Value(false), Value(kNone));
    Return(sum_loss);
  };
  // enum Reduction : int64_t {REDUCTION_SUM = 0,MEAN = 1,NONE = 2,};
  auto reduction_not_none_branch = [&]() {
    auto is_reduction_mean = Equal(reduction, Value(1));
    Return(If(is_reduction_mean, reduction_mean_branch, reduction_sum_branch, (loss, reduction, class_dim)));
  };

  auto reduction_none_branch = [&]() { Return(loss); };

  auto is_reduction_none = Equal(reduction, Value(2));
  loss = If(is_reduction_none, reduction_none_branch, reduction_not_none_branch, (loss, reduction, class_dim));
  Return(loss);
}
EndFunction(MultilabelSoftMarginLoss)
}  // namespace mindspore::prim
