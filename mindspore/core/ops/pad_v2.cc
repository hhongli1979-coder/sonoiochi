/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/pad_v2.h"
#include <vector>
#include <string>
#include <memory>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kPaddingsDims = 2;
constexpr size_t kPaddingsInnerSize = 2;

bool CheckPaddingsShape(size_t x_rank, const ShapeVector &paddings_shape) {
  for (const auto &sh : paddings_shape) {
    if (sh == -2) {
      return true;
    }
  }
  return paddings_shape.size() == kPaddingsDims && static_cast<size_t>(paddings_shape[0]) == x_rank &&
         static_cast<size_t>(paddings_shape[1]) == kPaddingsInnerSize;
}

bool GetPaddingsValue(const std::string &prim_name, size_t x_rank, const std::vector<AbstractBasePtr> &input_args,
                      std::vector<int64_t> *paddings_value) {
  auto paddings = input_args[kInputIndex1];
  MS_EXCEPTION_IF_NULL(paddings);
  MS_EXCEPTION_IF_NULL(paddings_value);
  auto paddings_v = paddings->BuildValue();
  MS_EXCEPTION_IF_NULL(paddings_v);
  if (paddings->isa<abstract::AbstractTensor>()) {
    auto paddings_shape = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, kInputIndex1)->shape();
    if (!CheckPaddingsShape(x_rank, paddings_shape)) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the shape of 'paddings' must be (" << x_rank
                               << ", 2), but got " << paddings_shape;
    }
    if (paddings_v->isa<tensor::Tensor>()) {
      *paddings_value = CheckAndConvertUtils::CheckTensorIntValue("paddings", paddings_v, prim_name);
    } else {
      return false;
    }
  } else {
    MS_EXCEPTION(TypeError) << "For '" << prim_name << "', 'paddings' must be Tensor, but got " << paddings->ToString();
  }
  return true;
}

abstract::ShapePtr PadV2InferShape(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  ShapeVector out_shape;
  auto x_shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name, input_args, kInputIndex0);
  auto x_shape = x_shape_ptr->shape();
  // input_x is dynamic shape
  if (x_shape_ptr->IsDynamic()) {
    for (const auto &sh : x_shape) {
      if (sh == -2) {
        out_shape.push_back(sh);
      } else {
        out_shape.push_back(-1);
      }
    }
    return std::make_shared<abstract::Shape>(out_shape);
  }
  // input_x is static shape
  auto x_rank = x_shape.size();
  std::vector<int64_t> paddings_value;
  if (!GetPaddingsValue(prim_name, x_rank, input_args, &paddings_value)) {
    // paddings value not acquired
    for (size_t i = 0; i < x_rank; ++i) {
      out_shape.push_back(-1);
    }
    return std::make_shared<abstract::Shape>(out_shape);
  }
  if (paddings_value.size() != x_rank * kPaddingsInnerSize) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', the size of paddings must be " << x_rank << " * "
                             << kPaddingsInnerSize << ", but got " << paddings_value.size();
  }
  for (size_t i = 0; i < x_rank; ++i) {
    auto sh = x_shape[i] + paddings_value[2 * i] + paddings_value[2 * i + 1];
    out_shape.push_back(sh);
  }
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr PadV2InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  auto paddings_v = input_args[kInputIndex1]->BuildValue();
  MS_EXCEPTION_IF_NULL(paddings_v);
  const std::set<TypePtr> paddings_valid_types = {kInt32, kInt64};
  auto paddings_type = input_args[kInputIndex1]->BuildType();
  (void)CheckAndConvertUtils::CheckTensorTypeValid("paddings", paddings_type, paddings_valid_types, prim_name);
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[kInputIndex0]->BuildType(), {kTensorType},
                                             prim_name);
}
}  // namespace

MIND_API_OPERATOR_IMPL(PadV2, BaseOperator);
AbstractBasePtr PadV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (auto item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = PadV2InferType(primitive, input_args);
  auto infer_shape = PadV2InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(PadV2, prim::kPrimPadV2, PadV2Infer, nullptr, true);
REGISTER_HOST_DEPENDS(kNamePadV2, {1});
}  // namespace ops
}  // namespace mindspore
