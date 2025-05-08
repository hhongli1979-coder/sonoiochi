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

#include "mindspore/ccsrc/frontend/operator/meta_dsl/func_op/cov.h"
#include <unordered_set>
#include "ir/dtype/type.h"
#include "utils/shape_utils.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/ops_utils/op_constants.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_v.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_e.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"

namespace mindspore::prim {
void CheckCovInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  const auto &input_shape = input_args[kIndex0]->GetShape()->GetShapeVector();
  const auto &input_type = input_args[kIndex0]->GetType()->cast_ptr<TensorType>()->element()->type_id();
  if (!IsDynamicRank(input_shape) && input_shape.size() > kDim2) {
    MS_EXCEPTION(ValueError) << "For Cov, the dim of input should be less or equal to 2"
                             << ", but got dim of input is " << input_shape.size() << ".";
  }
  const std::unordered_set<TypeId> input_valid_types = {kNumberTypeInt8,    kNumberTypeInt16,   kNumberTypeInt32,
                                                        kNumberTypeInt64,   kNumberTypeUInt8,   kNumberTypeFloat16,
                                                        kNumberTypeFloat32, kNumberTypeBFloat16};
  if (input_valid_types.find(input_type) == input_valid_types.end()) {
    MS_EXCEPTION(TypeError) << "For Cov, " << input_args[kIndex0]->GetType() << " is not supported for input.";
  }

  int64_t num_observations = -1;
  if (!IsDynamic(input_shape)) {
    if (input_shape.size() == 1) {
      num_observations = input_shape[kIndex0];
    } else {
      num_observations = input_shape[kIndex1];
    }
  }

  if (!input_args[kIndex2]->GetType()->isa<TypeNone>()) {
    const auto &fw_shape = input_args[kIndex2]->GetShape()->GetShapeVector();
    const auto &fw_type = input_args[kIndex2]->GetType()->cast_ptr<TensorType>()->element()->type_id();

    if (!IsDynamicRank(fw_shape) && fw_shape.size() > kDim1) {
      MS_EXCEPTION(ValueError) << "For Cov, the dim of fweights should be less or equal to 1"
                               << ", but got dim of fweights is " << fw_shape.size() << ".";
    }
    const std::unordered_set<TypeId> fw_valid_types = {kNumberTypeInt8, kNumberTypeInt16, kNumberTypeInt32,
                                                       kNumberTypeInt64, kNumberTypeUInt8};
    if (fw_valid_types.find(fw_type) == fw_valid_types.end()) {
      MS_EXCEPTION(TypeError) << "For Cov, " << input_args[kIndex2]->GetType() << " is not supported for fweights.";
    }
    if (!IsDynamic(fw_shape) && !IsDynamic(input_shape) && fw_shape[kIndex0] != num_observations) {
      MS_EXCEPTION(ValueError) << "For Cov, the numel of fweights should be equal to input observations"
                               << ", but got numel of fweights is " << fw_shape[kIndex0] << ".";
    }
  }

  if (!input_args[kIndex3]->GetType()->isa<TypeNone>()) {
    const auto &aw_shape = input_args[kIndex3]->GetShape()->GetShapeVector();
    const auto &aw_type = input_args[kIndex3]->GetType()->cast_ptr<TensorType>()->element()->type_id();

    if (!IsDynamicRank(aw_shape) && aw_shape.size() > kDim1) {
      MS_EXCEPTION(ValueError) << "For Cov, the dim of aweights should be less or equal to 1"
                               << ", but got dim of aweights is " << aw_shape.size() << ".";
    }
    const std::unordered_set<TypeId> aw_valid_types = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeBFloat16};
    if (aw_valid_types.find(aw_type) == aw_valid_types.end()) {
      MS_EXCEPTION(TypeError) << "For Cov, " << input_args[kIndex3]->GetType() << " is not supported for aweights.";
    }
    if (!IsDynamic(aw_shape) && !IsDynamic(input_shape) && aw_shape[kIndex0] != num_observations) {
      MS_EXCEPTION(ValueError) << "For Cov, the numel of aweights should be equal to input observations"
                               << ", but got numel of aweights is " << aw_shape[kIndex0] << ".";
    }
  }
}

BeginFunction(Cov, input_tensor, correction, fweights, aweights) {
  auto get_input = [&](const NodePtr &input_tensor) {
    auto true_branch = [&]() { Return(input_tensor); };
    auto false_branch = [&]() { Return(Call(Prim(Reshape), input_tensor, Value(std::vector<int64_t>{1, -1}))); };
    return If(Equal(Call(Prim(Rank), input_tensor), Value(2)), true_branch, false_branch, (input_tensor));
  };
  auto input = get_input(input_tensor);

  auto num_observations = Call(Prim(ScalarToTensor), GetItem(Call(Prim(Shape), input), Value(1)), Value(kNone));
  auto get_fw = [&](const NodePtr &fweights, const NodePtr &num_observations) {
    auto true_branch = [&]() {
      auto check_fw = [&](const NodePtr &fweights, const NodePtr &num_observations) {
        auto true_branch = [&]() { Return(fweights); };
        auto false_branch = [&]() { Return(Raise("ValueError", "For Cov, fweights cannot be negative")); };
        return If(Or(Equal(num_observations, Value(0)), GreaterEqual(Call(Prim(Min), fweights), Value(0))), true_branch,
                  false_branch, (fweights));
      };
      Return(check_fw(fweights, num_observations));
    };
    auto false_branch = [&]() { Return(fweights); };
    return If(IsNotNone(fweights), true_branch, false_branch, (fweights, num_observations));
  };
  NodePtr w = get_fw(fweights, num_observations);

  auto get_aw = [&](const NodePtr &aweights, const NodePtr &num_observations) {
    auto true_branch = [&]() {
      auto check_aw = [&](const NodePtr &aweights, const NodePtr &num_observations) {
        auto true_branch = [&]() { Return(aweights); };
        auto false_branch = [&]() { Return(Raise("ValueError", "For Cov, aweights cannot be negative")); };
        return If(Or(Equal(num_observations, Value(0)), GreaterEqual(Call(Prim(Min), aweights), Value(0))), true_branch,
                  false_branch, (aweights));
      };
      Return(check_aw(aweights, num_observations));
    };
    auto false_branch = [&]() { Return(aweights); };
    return If(IsNotNone(aweights), true_branch, false_branch, (aweights, num_observations));
  };
  NodePtr aw = get_aw(aweights, num_observations);

  auto get_w = [&](const NodePtr &w, const NodePtr &aw) {
    auto true_branch = [&]() {
      auto cal_w = [&](const NodePtr &w, const NodePtr &aw) {
        auto true_branch = [&]() { Return(aw); };
        auto false_branch = [&]() { Return(Call(Prim(Mul), aw, w)); };
        return If(IsNone(w), true_branch, false_branch, (w, aw));
      };
      Return(cal_w(w, aw));
    };
    auto false_branch = [&]() { Return(w); };
    return If(IsNotNone(aw), true_branch, false_branch, (w, aw));
  };
  w = get_w(w, aw);

  auto get_w_sum = [&](const NodePtr &num_observations, const NodePtr &w) {
    auto true_branch = [&]() { Return(num_observations); };
    auto false_branch = [&]() { Return(Call(Prim(SumExt), w, Value(kNone), Value(false), Value(kNone))); };
    return If(IsNone(w), true_branch, false_branch, (num_observations, w));
  };
  auto w_sum = get_w_sum(num_observations, w);

  auto check_w_sum = [&](const NodePtr &w, const NodePtr &w_sum) {
    auto true_branch = [&]() { Return(Raise("ValueError", "weights sum equals zero, can't be normalized")); };
    auto false_branch = [&]() { Return(w_sum); };
    return If(And(IsNotNone(w), Equal(w_sum, Value(0))), true_branch, false_branch, (w_sum));
  };
  w_sum = check_w_sum(w, w_sum);

  auto get_avg = [&](const NodePtr &input, const NodePtr &w, const NodePtr &w_sum) {
    auto true_branch = [&]() {
      auto sum_term = Call(Prim(SumExt), input, Value(std::vector<int64_t>{1}), Value(false), Value(kNone));
      Return(Call(Prim(Div), sum_term, w_sum));
    };
    auto false_branch = [&]() {
      auto sum_term =
        Call(Prim(SumExt), Call(Prim(Mul), input, w), Value(std::vector<int64_t>{1}), Value(false), Value(kNone));
      Return(Call(Prim(Div), sum_term, w_sum));
    };
    return If(IsNone(w), true_branch, false_branch, (input, w, w_sum));
  };
  auto avg = get_avg(input, w, w_sum);

  auto get_norm_factor = [&](const NodePtr &w, const NodePtr &w_sum, const NodePtr &aweights,
                             const NodePtr &correction) {
    auto true_branch = [&]() {
      auto correction_term =
        Call(Prim(Muls), Call(Prim(SumExt), Call(Prim(Mul), w, aweights), Value(kNone), Value(false), Value(kNone)),
             correction);
      auto div_term = Call(Prim(Div), correction_term, w_sum);
      Return(Call(Prim(SubExt), w_sum, div_term, Value(1)));
    };
    auto false_branch = [&]() { Return(Call(Prim(SubExt), w_sum, correction, Value(1))); };
    return If(And(And(IsNotNone(w), IsNotNone(aweights)), NotEqual(correction, Value(0))), true_branch, false_branch,
              (w, w_sum, aweights, correction));
  };
  auto norm_factor = get_norm_factor(w, w_sum, aweights, correction);

  auto check_norm_factor = [&](const NodePtr &norm_factor) {
    auto true_branch = [&]() { Return(Call(Prim(InplaceZero), norm_factor)); };
    auto false_branch = [&]() { Return(norm_factor); };
    return If(Equal(Call(Prim(LessEqual), norm_factor, Value(0)), Value(true)), true_branch, false_branch,
              (norm_factor));
  };
  norm_factor = check_norm_factor(norm_factor);

  auto expand_dims_term = Call(Prim(ExpandDims), avg, Value(1));
  input = Call(Prim(SubExt), input, expand_dims_term, Value(1));

  auto get_c = [&](const NodePtr &input, const NodePtr &w) {
    auto true_branch = [&]() { Return(Call(Prim(Mm), input, Call(Prim(TExt), Call(Prim(Mul), input, w)))); };
    auto false_branch = [&]() { Return(Call(Prim(Mm), input, Call(Prim(TExt), input))); };
    return If(IsNotNone(w), true_branch, false_branch, (input, w));
  };
  auto c = get_c(input, w);

  auto squeeze_term = Call(Prim(Div), c, norm_factor);
  auto output_tensor = Call(Prim(Squeeze), squeeze_term, Value(std::vector<int64_t>{}));
  Return(output_tensor);
}
EndFunction(Cov)
}  // namespace mindspore::prim
