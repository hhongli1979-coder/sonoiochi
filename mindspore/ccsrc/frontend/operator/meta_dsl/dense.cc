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

#include "frontend/operator/meta_dsl/dense.h"
#include "utils/core_op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "ops_utils/op_constants.h"

namespace mindspore::meta {
namespace {
void CheckDenseType(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  constexpr auto kInputNum = 3;
  auto input_len = SizeToLong(input_args.size());
  MS_CHECK_VALUE(
    SizeToLong(input_args.size()) == kInputNum,
    CheckAndConvertUtils::FormatCheckIntegerMsg("input_args number", input_len, kEqual, kInputNum, primitive));
  auto x_shp = input_args[kIndex0]->GetShape()->GetShapeVector();
  auto w_shp = input_args[kIndex1]->GetShape()->GetShapeVector();
  if (IsDynamicRank(x_shp) || IsDynamicRank(w_shp)) {
    return;
  }

  const size_t kZero = 0;
  const size_t kOne = 1;
  const size_t kTwo = 2;
  if (w_shp.size() == kOne) {
    const auto kDimW = " if the dim of w is 1.";
    if (x_shp.size() < kOne) {
      MS_EXCEPTION(ValueError) << "The dim of x should be at least 1" << kDimW;
    }
    if (x_shp[x_shp.size() - 1] != w_shp[0]) {
      MS_EXCEPTION(ValueError) << "The value of x.shape[-1] should be equal to w.shape[0]" << kDimW;
    }
    if (!input_args[kIndex2]->GetType()->isa<TypeNone>()) {
      auto b_shp = input_args[kIndex2]->GetShape()->GetShapeVector();
      if (b_shp.size() != kZero) {
        MS_EXCEPTION(ValueError) << "The dim of b should be equal to 0" << kDimW;
      }
    }
    return;
  }

  const auto kDimW = " if the dim of w is 2.";
  if (w_shp.size() != kTwo) {
    MS_EXCEPTION(ValueError) << "The dim of w should be equal to 1 or 2.";
  }
  if (x_shp.size() < kOne) {
    MS_EXCEPTION(ValueError) << "The dim of x should be at least 1" << kDimW;
  }
  if (!input_args[kIndex2]->GetType()->isa<TypeNone>()) {
    auto b_shp = input_args[kIndex2]->GetShape()->GetShapeVector();
    if (b_shp.size() != kZero && b_shp.size() != kOne) {
      MS_EXCEPTION(ValueError) << "The dim of b should be equal to 0 or 1" << kDimW;
    }
  }

  auto x_col = x_shp[x_shp.size() - kDim1];
  auto w_row = w_shp[kDim1];
  if (x_col != abstract::Shape::kShapeDimAny && w_row != abstract::Shape::kShapeDimAny && x_col != w_row &&
      x_col >= 0 && w_row >= 0) {
    MS_EXCEPTION(ValueError) << "Dense shape error, got x_col: " << x_col << ", w_row: " << w_row
                             << ". In Dense x_col and w_row should be equal." << kDimW;
  }
}

void CheckDenseShape(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  auto op_name = primitive->name();
  const std::set valid_types = {kUInt8,   kInt8,    kInt16,   kInt32,     kInt64,     kBFloat16,
                                kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[kIndex0]->GetType());
  (void)types.emplace("w", input_args[kIndex1]->GetType());
  if (!input_args[kIndex2]->GetType()->isa<TypeNone>()) {
    (void)types.emplace("b", input_args[kIndex2]->GetType());
  }
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);
}
}  // namespace

void CheckDenseInputs(const PrimitivePtr &primitive, const AbstractBasePtrList &input_args) {
  CheckDenseType(primitive, input_args);
  CheckDenseShape(primitive, input_args);
}

BeginFunction(Dense, input, weight, bias) {
  auto get_transpose_perm = [&](const NodePtr &weight) {
    auto size = Call(kPrimRank, weight);
    auto true_branch = [&]() {
      auto perm = Call(kPrimMakeRange, size);
      perm = Call(kPrimTupleSetItem, perm, Value(0), Value(0));
      Return(perm);
    };
    auto false_branch = [&]() {
      auto perm = Call(kPrimMakeRange, size);
      auto minus_one = Call(kPrimScalarSub, size, Value(1));
      auto minus_two = Call(kPrimScalarSub, size, Value(2));
      perm = Call(kPrimTupleSetItem, perm, minus_one, minus_two);
      perm = Call(kPrimTupleSetItem, perm, minus_two, minus_one);
      Return(perm);
    };
    return If(Less(size, Value(2)), true_branch, false_branch, (size));
  };

  auto perm = get_transpose_perm(weight);
  auto weight_transposed = Call(kPrimTranspose, weight, perm);
  auto contiguous_out = Call(kPrimContiguous, weight_transposed);
  auto output = Call(kPrimMatMulExt, input, contiguous_out);
  auto true_branch = [&]() { Return(Call(kPrimAdd, output, bias)); };
  auto false_branch = [&]() { Return(output); };
  Return(If(IsNotNone(bias), true_branch, false_branch, (output, bias)));
}
EndFunction(Dense)
}  // namespace mindspore::meta
