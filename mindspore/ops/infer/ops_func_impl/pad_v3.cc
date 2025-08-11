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

#include "infer/ops_func_impl/pad_v3.h"

#include <memory>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <utility>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "base/base.h"
#include "base/float16.h"
#include "ir/anf.h"
#include "ir/primitive.h"
#include "ir/tensor.h"
#include "mindapi/base/type_id.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/math_ops.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "mindspore/core/include/utils/ms_context.h"
#include "mindspore/ops/op_def/op_enum.h"

namespace mindspore {
namespace ops {
namespace {
constexpr auto nTwo = 2;
constexpr auto kPaddingsSizeTwo = 2;
constexpr auto kPaddingsSizeFour = 4;
constexpr auto kConstantInput = 3;

void CheckPaddingSizeAndInputRank(const PrimitivePtr &primitive, const int64_t paddings_size, const int64_t x_rank,
                                  Mode mode) {
  constexpr int64_t kPaddingsSizeSix = 6;
  const auto &prim_name = primitive->name();
  if (mode == Mode::CONSTANT) {
    if (paddings_size / nTwo > x_rank) {
      MS_EXCEPTION(ValueError)
        << "For '" << prim_name
        << "' constant mode, paddings length too large for input dims, the pad dims must be less than or equal to "
        << x_rank;
    }
    if (paddings_size % nTwo == 1) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "' constant mode, paddings length must be divisible by 2";
    }
  } else {
    static std::unordered_map<int64_t, int64_t> PaddingSizeAndInputRankMap{
      {kPaddingsSizeTwo, 3}, {kPaddingsSizeFour, 4}, {kPaddingsSizeSix, 5}};
    auto it = PaddingSizeAndInputRankMap.find(paddings_size);
    if (it != PaddingSizeAndInputRankMap.end()) {
      (void)CheckAndConvertUtils::CheckInteger(
        "when padding's size equals to " + std::to_string(paddings_size) + ", input dims", x_rank, kEqual, it->second,
        prim_name);
    } else {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the length of paddings must be 2, 4 or 6, but got "
                               << paddings_size;
    }
  }
}

void PaddingsSizeCheck(const PrimitivePtr &primitive, const int64_t paddings_size, const int64_t x_rank, Mode mode,
                       bool is_dyn_paddings) {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice && is_dyn_paddings) {
    if (paddings_size / nTwo != x_rank) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', paddings length must be equal to "
                               << x_rank * nTwo;
    }
    return;
  }
  CheckPaddingSizeAndInputRank(primitive, paddings_size, x_rank, mode);
}

void PaddingsValueCheck(const std::string &prim_name, const std::vector<int64_t> &x_shape,
                        const std::vector<int64_t> &paddings_val) {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice) {
    (void)CheckAndConvertUtils::CheckPositiveVector("paddings", paddings_val, prim_name);
  }
  auto x_shape_reverse = x_shape;
  std::reverse_copy(x_shape.begin(), x_shape.end(), x_shape_reverse.begin());
  for (size_t i = 0; i < paddings_val.size(); i++) {
    if (paddings_val[i] < 0) {
      (void)CheckAndConvertUtils::CheckInteger("paddings_value", paddings_val[i], CompareEnum::kGreaterEqual,
                                               -x_shape_reverse[i / nTwo], prim_name);
    }
  }
}

void ReflectModeCheck(const std::string &prim_name, const int64_t paddings_size, std::vector<int64_t> x_shape,
                      std::vector<int64_t> paddings_val, const int64_t x_rank, bool is_paddings_changed) {
  if (is_paddings_changed || IsDynamic(x_shape)) {
    return;
  }

  constexpr int64_t kReflectMaxDims = 4;
  (void)CheckAndConvertUtils::CheckInteger("input dims for reflect mode", x_rank, kLessEqual, kReflectMaxDims,
                                           prim_name);
  if (paddings_size == kPaddingsSizeTwo) {
    if (paddings_val[0] >= x_shape[kIndex2] || paddings_val[1] >= x_shape[kIndex2]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "' reflect mode, Padding size must be less than the corresponding input dimension"
                               << ", but got: padding (" << paddings_val[0] << ',' << paddings_val[1]
                               << ") at dimension 2 of input:[" << x_shape[kIndex2] << "]";
    }
  }
  if (paddings_size == kPaddingsSizeFour) {
    if (paddings_val[0] >= x_shape[kIndex3] || paddings_val[1] >= x_shape[kIndex3]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "' reflect mode, Padding size must be less than the corresponding input dimension"
                               << ", but got: padding (" << paddings_val[0] << ',' << paddings_val[1]
                               << ") at dimension 3 of input:[" << x_shape[kIndex3] << "]";
    }
    if (paddings_val[kIndex2] >= x_shape[kIndex2] || paddings_val[kIndex3] >= x_shape[kIndex2]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "' reflect mode, Padding size must be less than the corresponding input dimension"
                               << ", but got: padding (" << paddings_val[kIndex2] << ',' << paddings_val[kIndex3]
                               << ") at dimension 2 of input:[" << x_shape[kIndex2] << "]";
    }
  }
}

abstract::ShapePtr PaddingWithOnlyPaddingLength(const PrimitivePtr &primitive, const std::vector<int64_t> &x_shape,
                                                size_t padding_length) {
  (void)CheckAndConvertUtils::CheckInteger("paddings_length", SizeToLong(padding_length), kLessEqual,
                                           SizeToLong(x_shape.size() * nTwo), primitive->name());
  size_t pad_dim = 0;
  if (padding_length >= 1) {
    pad_dim = padding_length / nTwo;
  }
  auto out_shape = x_shape;
  auto dim_size = x_shape.size();
  for (size_t i = dim_size - pad_dim; i < dim_size; ++i) {
    out_shape[i] = abstract::Shape::kShapeDimAny;
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

abstract::ShapePtr PaddingNoTensor(const PrimitivePtr &primitive, const std::vector<int64_t> &paddings_shape,
                                   const std::vector<int64_t> &x_shape) {
  (void)CheckAndConvertUtils::CheckInteger("paddings_dim", SizeToLong(paddings_shape.size()), kEqual, kDim1, "PadV3");
  return PaddingWithOnlyPaddingLength(primitive, x_shape, paddings_shape[kIndex0]);
}

std::pair<bool, bool> CheckAscendInputDimAnfFetchPaddingInfo(const PrimitivePtr &primitive, const size_t &x_dim,
                                                             const std::string &prim_name) {
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice && x_dim > kDim5) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the dimension of 'x' must be no more than " << kDim5
                             << " while running in Ascend.";
  }

  bool is_paddings_changed{false};
  if (primitive->HasAttr("is_paddings_changed")) {
    MS_LOG(INFO) << "For " << prim_name
                 << ", the paddings' val has been changed in ascend backend pass, which causes paddings' size expanded "
                    "to 2 times x_rank";
    is_paddings_changed = GetValue<bool>(primitive->GetAttr("is_paddings_changed"));
  }
  bool is_dyn_paddings{false};
  if (primitive->HasAttr("is_dyn_paddings")) {
    is_dyn_paddings = GetValue<bool>(primitive->GetAttr("is_dyn_paddings"));
  }

  return std::make_pair(is_paddings_changed, is_dyn_paddings);
}

void AscendTransformPaddingsAttr(const PrimitivePtr &primitive,
                                 std::vector<std::pair<int64_t, int64_t>> *ori_paddings_attr) {
  // If the `paddings` comes from the node added by pass, there are two features as followed:
  // 1. the length of `paddings` is twice than the rank of `x`.
  // 2. the mapper between `x` and `paddings` is lower to lower,
  //    which is different from that in another backends, which is lower to higher.
  // So, the transform should be activated only where the `paddings` is from the node added by pass.
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  if (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kAscendDevice) {
    auto is_dyn_paddings = primitive->GetAttr("is_dyn_paddings");
    if (is_dyn_paddings != nullptr && GetValue<bool>(is_dyn_paddings)) {
      std::reverse(ori_paddings_attr->begin(), ori_paddings_attr->end());
    }
  }
}

std::vector<std::pair<int64_t, int64_t>> PadV3DealWithPaddings(const PrimitivePtr &primitive,
                                                               const std::vector<int64_t> &x_shape,
                                                               const std::vector<int64_t> &ori_paddings_val, Mode mode,
                                                               bool paddings_contiguous, bool is_paddings_changed,
                                                               bool is_dyn_paddings) {
  const auto &prim_name = primitive->name();
  auto x_rank = SizeToLong(x_shape.size());
  int64_t paddings_size = SizeToLong(ori_paddings_val.size());

  if (mode != Mode::CONSTANT) {
    constexpr int64_t kOtherMinDims = 3;
    (void)CheckAndConvertUtils::CheckInteger("input dims for edge, reflect or circular mode", x_rank, kGreaterEqual,
                                             kOtherMinDims, prim_name);
    if (mode == Mode::REFLECT) {
      ReflectModeCheck(prim_name, paddings_size, x_shape, ori_paddings_val, x_rank, is_paddings_changed);
    } else {
      constexpr int64_t kEdgeMaxDims = 5;
      (void)CheckAndConvertUtils::CheckInteger("input dims for edge mode", x_rank, kLessEqual, kEdgeMaxDims, prim_name);
    }
  }

  std::vector<int64_t> paddings_val(ori_paddings_val);
  if (is_paddings_changed) {
    // (0, 1, 2, 3, 4, 5, 6, 7) -> (6, 7, 4, 5, 2, 3, 0, 1)
    std::reverse(paddings_val.begin(), paddings_val.end());
    for (size_t i = 1; i < paddings_val.size(); i += kIndex2) {
      std::swap(paddings_val[i - 1], paddings_val[i]);
    }
  } else {
    PaddingsSizeCheck(primitive, paddings_size, x_rank, mode, is_dyn_paddings);
    // Checker: whether paddings_value + x_shape_value < 0 or not
    PaddingsValueCheck(prim_name, x_shape, ori_paddings_val);
    if (!paddings_contiguous) {
      std::vector<int64_t> tmp = paddings_val;
      for (int64_t i = 0; i < paddings_size; ++i) {
        if (i % nTwo == 0) {
          paddings_val[LongToSize(i)] = tmp[LongToSize(i / nTwo)];
        } else {
          paddings_val[LongToSize(i)] = tmp[LongToSize((i + paddings_size) / nTwo)];
        }
      }
    }
  }

  std::vector<std::pair<int64_t, int64_t>> paddings_attr;
  for (int64_t i = 0; i < x_rank; ++i) {
    if (nTwo * i >= paddings_size) {
      paddings_attr.push_back(std::make_pair(int64_t(0), int64_t(0)));
    } else {
      paddings_attr.push_back(
        std::make_pair(paddings_val[LongToSize(nTwo * i)], paddings_val[LongToSize(nTwo * i + 1)]));
    }
  }
  AscendTransformPaddingsAttr(primitive, &paddings_attr);
  return paddings_attr;
}

abstract::ShapePtr PadV3InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  auto x_shape_ptr = input_args[kIndex0]->GetShape();
  MS_EXCEPTION_IF_NULL(x_shape_ptr);
  if (x_shape_ptr->IsDimUnknown()) {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>{abstract::Shape::kShapeRankAny});
  }

  const auto &x_shape = x_shape_ptr->GetShapeVector();
  auto dim_size = x_shape.size();
  if (dim_size == 0) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the dimension of 'x' must bigger than 0.";
  }
  auto [is_paddings_changed, is_dyn_paddings] = CheckAscendInputDimAnfFetchPaddingInfo(primitive, dim_size, prim_name);

  auto mode_opt = GetScalarValue<int64_t>(input_args[kIndex3]->GetValue());
  auto paddings_contiguous_opt = GetScalarValue<bool>(input_args[kIndex4]->GetValue());
  if (!mode_opt.has_value() || !paddings_contiguous_opt.has_value()) {
    MS_EXCEPTION(RuntimeError) << "For " << prim_name << ", `mode` and `paddings_contiguous` should be const.";
  }
  auto mode = static_cast<Mode>(mode_opt.value());
  auto paddings_contiguous = paddings_contiguous_opt.value();

  std::vector<int64_t> ori_paddings_val;
  auto padding_type = input_args[kIndex1]->GetType();
  if (padding_type->isa<TensorType>()) {
    auto paddings_shape = input_args[kIndex1]->GetShape()->GetShapeVector();
    if (IsDynamic(paddings_shape)) {
      return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
    }
    auto paddings_value = input_args[kIndex1]->GetValue();
    MS_EXCEPTION_IF_NULL(paddings_value);
    if (paddings_value->ContainsValueAny()) {
      return PaddingNoTensor(primitive, paddings_shape, x_shape);
    }
    ori_paddings_val =
      CheckAndConvertUtils::CheckTensorIntValue("paddings value", paddings_value, prim_name, padding_type);
  } else if (padding_type->isa<Tuple>() || padding_type->isa<List>()) {
    auto ori_paddings_val_opt = GetArrayValue<int64_t>(input_args[kIndex1]->GetValue());
    if (!ori_paddings_val_opt.has_value()) {
      return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
    }
    auto ori_paddings_array = ori_paddings_val_opt.value();
    if (ori_paddings_array.HasUnknownValue()) {
      return PaddingWithOnlyPaddingLength(primitive, x_shape, ori_paddings_array.size());
    }
    ori_paddings_val = ori_paddings_array.ToVector();
  } else {
    return std::make_shared<abstract::Shape>(std::vector<int64_t>(dim_size, abstract::Shape::kShapeDimAny));
  }

  auto paddings_attr = PadV3DealWithPaddings(primitive, x_shape, ori_paddings_val, mode, paddings_contiguous,
                                             is_paddings_changed, is_dyn_paddings);

  std::vector<int64_t> out_shape;
  for (size_t i = 0; i < dim_size; ++i) {
    int64_t new_dim_size{0};
    if (x_shape[i] == abstract::Shape::kShapeDimAny) {
      new_dim_size = abstract::Shape::kShapeDimAny;
    } else {
      auto index = dim_size - i - 1;
      new_dim_size = x_shape[i] + paddings_attr[index].first + paddings_attr[index].second;
      (void)CheckAndConvertUtils::CheckInteger("output size", new_dim_size, kGreaterThan, 0, prim_name);
    }
    (void)out_shape.emplace_back(new_dim_size);
  }

  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr PadV3InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const auto &prim_name = primitive->name();
  std::map<std::string, TypePtr> args = {{"x", input_args[0]->GetType()}};
  auto mode_opt = GetScalarValue<int64_t>(input_args[kIndex3]->GetValue());
  if (!mode_opt.has_value()) {
    MS_EXCEPTION(RuntimeError) << "For " << prim_name << ", `mode` should be const.";
  }
  auto mode = static_cast<Mode>(mode_opt.value());
  if (mode == Mode::CONSTANT) {
    return CheckAndConvertUtils::CheckTensorTypeSame(
      args,
      {kInt, kInt8, kInt16, kInt32, kInt64, kUInt, kUInt8, kUInt16, kFloat, kBFloat16, kFloat16, kFloat32, kFloat64,
       kComplex64, kComplex128, kBool},
      prim_name);
  } else {
    return CheckAndConvertUtils::CheckTensorTypeSame(args,
                                                     {kInt, kInt8, kInt16, kInt32, kInt64, kUInt, kUInt8, kUInt16,
                                                      kFloat, kFloat16, kFloat32, kFloat64, kComplex64, kComplex128},
                                                     prim_name);
  }
}
}  // namespace

BaseShapePtr PadV3FuncImpl::InferShape(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  return PadV3InferShape(primitive, input_args);
}

TypePtr PadV3FuncImpl::InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
  return PadV3InferType(primitive, input_args);
}

int32_t PadV3FuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) const {
  const auto &prim_name = primitive->name();
  auto mode_opt = GetScalarValue<int64_t>(input_args[kIndex3]->GetValue());
  if (!mode_opt.has_value()) {
    MS_EXCEPTION(RuntimeError) << "For " << prim_name << ", `mode` should be const.";
  }
  auto mode = static_cast<Mode>(mode_opt.value());
  static std::set<Mode> valid_modes{Mode::CONSTANT, Mode::REFLECT, Mode::EDGE, Mode::CIRCULAR};
  if (valid_modes.find(mode) == valid_modes.end()) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", mode should be const, reflect, edge or circular.";
  }

  auto constant_value_is_none = input_args[kIndex2]->GetType()->isa<TypeNone>();
  if (mode == Mode::CONSTANT && constant_value_is_none) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", when mode is constant, constant_value should not be none";
  } else if (mode != Mode::CONSTANT && !constant_value_is_none) {
    MS_EXCEPTION(ValueError) << "For " << prim_name << ", when mode is not constant, constant_value should be none";
  }

  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
