/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include "ops/grad/trace_grad.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {

abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int INDEX = 2;
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, INDEX, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape());
  auto x_shape = shape_map[kShape];
  MS_LOG(INFO) << "x_shape: " << x_shape;
  MS_LOG(INFO) << "x_shape[0]: " << x_shape[0];
  MS_LOG(INFO) << "x_shape.size: " << x_shape.size();

  // TraceGrad x_shape must be 2
  (void)CheckAndConvertUtils::CheckInteger("x shape size", x_shape[0], kEqual, 2, primitive->name());
  // build Trace output shape
  auto x = input_args[1]->BuildValue();
  auto x_tensor = x->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(x_tensor);
  auto data_size = x_tensor->DataSize();
  auto type_id = x_tensor->data_type();
  ShapeVector out_shape = {};
  switch (type_id) {
    case kNumberTypeInt32: {
      int32_t *x_data = reinterpret_cast<int32_t *>(x_tensor->data_c());
      for (int i = 0; i < data_size; ++i) {
        out_shape.push_back(static_cast<int64_t>(x_data[i]));
      }
      break;
    }
    case kNumberTypeInt64: {
      int64_t *x_data = reinterpret_cast<int64_t *>(x_tensor->data_c());
      for (int i = 0; i < data_size; ++i) {
        out_shape.push_back(static_cast<int64_t>(x_data[i]));
      }
      break;
    }
    default: {
      MS_EXCEPTION(TypeError) << "TraceGradImpl InferShape ERROR";
    }
      return std::make_shared<abstract::Shape>(out_shape);
  }
  MS_LOG(INFO) << "out_shape: " << out_shape;
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("infer", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  MS_EXCEPTION_IF_NULL(input_args[0]);
  const std::set<TypePtr> valid_grad_types = {kInt8,    kInt16, kInt32,  kInt64,  kFloat16, kFloat32,
                                              kFloat64, kUInt8, kUInt16, kUInt32, kUInt64};
  const std::set<TypePtr> valid_shape_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTypeValid("x_shape", input_args[1]->BuildType(), valid_shape_types, prim->name());
  return CheckAndConvertUtils::CheckTypeValid("y_grad", input_args[0]->BuildType(), valid_grad_types, prim->name());
}
}  // namespace

AbstractBasePtr TraceGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                    InferShape(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(TraceGrad, prim::kPrimTraceGrad, TraceGradInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
