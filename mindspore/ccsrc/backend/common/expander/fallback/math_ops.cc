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

#include "backend/common/expander/fallback/fallback_irbuilder.h"
#include "include/common/utils/utils.h"
#include "utils/shape_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace expander {
namespace {
const std::set<TypeId> kIntergralSet = {kNumberTypeBool, kNumberTypeUInt8, kNumberTypeInt8, kNumberTypeInt16,
                                        kNumberTypeInt32};
}  // namespace
REG_FALLBACK_BUILDER("AddExt").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto y = ib->GetInput(kIndex1);
  auto alpha = ib->GetInput(kIndex2);
  auto alpha_tensor = ib->Cast(ib->ScalarToTensor(alpha, x->dtype()), y->dtype());
  return {x + y * alpha_tensor};
});

REG_FALLBACK_BUILDER("SubExt").SetBody(BODYFUNC(ib) {
  auto x = ib->GetInput(kIndex0);
  auto y = ib->GetInput(kIndex1);
  auto alpha = ib->GetInput(kIndex2);
  auto alpha_tensor = ib->Cast(ib->ScalarToTensor(alpha, x->dtype()), y->dtype());
  return {x - y * alpha_tensor};
});

REG_FALLBACK_BUILDER("MeanExt").SetBody(BODYFUNC(ib) {
  auto input = ib->GetInput(kIndex0);
  auto axis = ib->GetInput(kIndex1);
  auto keep_dims = ib->GetInput(kIndex2);
  auto dtype = ib->GetInput(kIndex3);

  auto dtype_type = dtype->abstract()->BuildType();
  MS_EXCEPTION_IF_NULL(dtype_type);
  // cppcheck-suppress *
  if (!dtype_type->isa<TypeNone>()) {
    auto dtype_opt = ops::GetScalarValue<int64_t>(dtype->BuildValue());
    MS_CHECK_VALUE(dtype_opt.has_value(), "For 'MeanExt', dtype must have valid value.");
    input = ib->Cast(input, TypeIdToType(static_cast<TypeId>(dtype_opt.value())));
  }

  auto axis_type = axis->abstract()->BuildType();
  MS_EXCEPTION_IF_NULL(axis_type);
  if (axis_type->isa<TypeNone>()) {
    axis = ib->Value<std::vector<int64_t>>({});
  }

  auto out = ib->Emit("ReduceMean", {input, axis, keep_dims});
  return {out};
});

REG_FALLBACK_BUILDER("SolveTriangularGrad").SetBody(BODYFUNC(ib) {
  constexpr int64_t KTransN = 0;
  constexpr int64_t KTransT = 1;
  constexpr int64_t KTransC = 2;
  auto reverse_perm = [](const ShapeVector &shape) -> ShapeVector {
    ShapeVector perm;
    for (int64_t i = SizeToLong(shape.size()) - 1; i >= 0; --i) {
      perm.push_back(i);
    }
    return perm;
  };
  auto a = ib->GetInput(kIndex0);
  auto out = ib->GetInput(kIndex1);
  auto dout = ib->GetInput(kIndex2);
  auto trans = ib->GetInput(kIndex3);
  auto lower = ib->GetInput(kIndex4);
  auto unit_diagonal = ib->GetInput(kIndex5);
  auto trans_value_ptr = trans->BuildValue();
  auto lower_value_ptr = lower->BuildValue();
  auto unit_diagonal_value_ptr = unit_diagonal->BuildValue();

  int64_t trans_value;
  bool lower_value;
  bool unit_diagonal_value;
  // in pynative mode, trans,lower,unit_diagonal is Tensor
  if (trans_value_ptr->isa<tensor::Tensor>()) {
    trans_value = ops::GetValueWithCheck<std::vector<int64_t>>(trans_value_ptr)[0];
    lower_value = ops::GetValueWithCheck<std::vector<bool>>(lower_value_ptr)[0];
    unit_diagonal_value = ops::GetValueWithCheck<std::vector<bool>>(unit_diagonal_value_ptr)[0];
  } else {
    // in graph mode, trans,lower,unit_diagonal is Scalar
    trans_value = GetValue<int64_t>(trans_value_ptr);
    lower_value = GetValue<bool>(lower_value_ptr);
    unit_diagonal_value = GetValue<bool>(unit_diagonal_value_ptr);
  }

  int64_t bp_trans = trans_value == KTransT || trans_value == KTransC ? KTransN : KTransT;
  auto grad_b = ib->Emit("SolveTriangular", {a, dout, ib->Value<int64_t>(bp_trans), ib->Value<bool>(lower_value),
                                             ib->Value<bool>(unit_diagonal_value)});
  auto a_shape = a->shape();
  auto row_size = a_shape[a_shape.size() - 2];
  auto grad_b_align = ib->Reshape(grad_b, {row_size, -1});
  auto x_align = ib->Reshape(out, {row_size, -1});
  NodePtr grad_a;
  if (bp_trans == KTransT) {
    auto conj = ib->Conj(x_align);
    grad_a = ib->MatMul(grad_b_align, ib->Transpose(conj, reverse_perm(conj->shape())));
  } else {
    auto conj = ib->Conj(grad_b_align);
    grad_a = ib->MatMul(x_align, ib->Transpose(conj, reverse_perm(conj->shape())));
  }
  int is_lower = static_cast<int>(lower_value);
  grad_a = ib->Neg(ib->Emit("MatrixBandPart", {grad_a, ib->Value(-is_lower), ib->Value(is_lower - 1)}));
  if (unit_diagonal_value) {
    auto fill_value = ib->Tensor(0, grad_a->dtype());
    auto fill = ib->Emit("FillV2", {ib->Value<ShapeVector>(ShapeVector(1, row_size)), fill_value});
    grad_a =
      ib->MatrixSetDiagV3(grad_a, fill,
                          ib->Emit("Zeros", {ib->Value<ShapeVector>(ShapeVector({2})),
                                             ib->Value<int64_t>(static_cast<int64_t>(TypeId::kNumberTypeInt32))}),
                          MakeValue("RIGHT_LEFT"));
  }
  return {grad_a, grad_b};
});

REG_FALLBACK_BUILDER("SumExt").SetBody(BODYFUNC(ib) {
  auto input = ib->GetInput(kIndex0);
  auto axis = ib->GetInput(kIndex1);
  auto keep_dims = ib->GetInput(kIndex2);
  auto dtype = ib->GetInput(kIndex3);

  auto dtype_type = dtype->abstract()->BuildType();
  MS_EXCEPTION_IF_NULL(dtype_type);
  if (!dtype_type->isa<TypeNone>()) {
    auto dtype_opt = ops::GetScalarValue<int64_t>(dtype->BuildValue());
    MS_CHECK_VALUE(dtype_opt.has_value(), "For 'SumExt', dtype must have valid value.");
    input = ib->Cast(input, TypeIdToType(static_cast<TypeId>(dtype_opt.value())));
  } else {
    auto input_type = input->dtype()->type_id();
    if (kIntergralSet.find(input_type) != kIntergralSet.end()) {
      input = ib->Cast(input, kInt64);
    }
  }

  auto axis_type = axis->abstract()->BuildType();
  MS_EXCEPTION_IF_NULL(axis_type);
  if (axis_type->isa<TypeNone>()) {
    axis = ib->Value<std::vector<int64_t>>({});
  }

  auto out = ib->Emit("ReduceSum", {input, axis, keep_dims, ib->Value<bool>(false)});
  return {out};
});
}  // namespace expander
}  // namespace mindspore
