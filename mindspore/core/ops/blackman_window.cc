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

#include <algorithm>
#include <memory>
#include <vector>
#include "ops/op_utils.h"
#include "ops/blackman_window.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {

namespace {

abstract::ShapePtr BlackmanWindowInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto window_length_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  if (window_length_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "window_length must be a 0-D tensor.";
  }

  auto window_length_value = input_args[0]->BuildValue();

  MS_LOG(INFO) << "isa<AnyValue>: " << window_length_value->isa<AnyValue>() << ", isa<None>: " << window_length_value->isa<None>();

  if (!window_length_value->isa<AnyValue>() && !window_length_value->isa<None>()){
    auto window_length_tensor = window_length_value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(window_length_tensor);

    std::vector<int64_t> out_shape;
    if (window_length_tensor->data_type() == kNumberTypeInt32) {
      auto window_length_ptr = reinterpret_cast<int *>(window_length_tensor->data_c());
      int64_t window_length = static_cast<int64_t>(*window_length_ptr);
      out_shape.push_back(window_length);
      if (window_length < 0 ){
        MS_EXCEPTION(ValueError) << "The value of window length must be positive.";
      }
    }else if (window_length_tensor->data_type() == kNumberTypeInt64){
      auto window_length_ptr = reinterpret_cast<int64_t *>(window_length_tensor->data_c());
      int64_t window_length = static_cast<int64_t>(*window_length_ptr);
      out_shape.push_back(window_length);
      if (window_length < 0 ){
        MS_EXCEPTION(ValueError) << "The value of window length must be positive.";
      }
    }
    return std::make_shared<abstract::Shape>(out_shape);
  } else if (window_length_value->isa<AnyValue>()) {
    auto window_length = GetValue<int64_t>(axis->BuildValue());
    MS_LOG(INFO) << "window_length: " << window_length;
  } else{
    MS_LOG(EXCEPTION) << "Input 'window_length' must be a const Tensor.";
  }
}

TypePtr BlackmanWindowInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto input_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(input_type);
  const std::set<TypePtr> valid_types = {kInt32, kInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("input_dtype", input_type, valid_types, prim->name());
  auto dtype_attr = prim->GetAttr("dtype");
  MS_EXCEPTION_IF_NULL(dtype_attr);
  auto infer_type = dtype_attr->cast<TypePtr>();
  MS_EXCEPTION_IF_NULL(infer_type);
  return infer_type;
}
}  // namespace

AbstractBasePtr BlackmanWindowInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, 
                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = BlackmanWindowInferType(primitive, input_args);
  auto infer_shape = BlackmanWindowInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(BlackmanWindow, prim::kPrimBlackmanWindow, BlackmanWindowInfer, nullptr, true);

}  // namespace ops
}  // namespace mindspore