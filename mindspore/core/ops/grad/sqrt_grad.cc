/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "ops/grad/sqrt_grad.h"
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include "abstract/param_validator.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
template <typename T>
void ImpleSqrtGrad(void *input1, void *input2, void *target, size_t size) {
  MS_EXCEPTION_IF_NULL(input1);
  MS_EXCEPTION_IF_NULL(input2);
  MS_EXCEPTION_IF_NULL(target);
  auto input_1 = static_cast<T *>(input1);
  auto input_2 = static_cast<T *>(input2);
  auto out = static_cast<T *>(target);
  for (size_t i = 0; i < size; ++i) {
    T coff = static_cast<T>(2);
    out[i] = input_2[i] / (input_1[i] * coff);
  }
}

abstract::ShapePtr SqrtGradInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto x = input_args[kInputIndex0]->BuildShape();
  MS_EXCEPTION_IF_NULL(x);
  auto shape_element = x->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_element);
  return shape_element;
}

TypePtr SqrtGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  std::map<std::string, TypePtr> types;
  (void)types.emplace("y", input_args[kInputIndex0]->BuildType());
  (void)types.emplace("dy", input_args[kInputIndex1]->BuildType());
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim_name);
  return input_args[kInputIndex0]->BuildType();
}
}  // namespace
MIND_API_BASE_IMPL(SqrtGrad, PrimitiveC, BaseOperator);
AbstractBasePtr SqrtGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const size_t kinputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kinputNum, primitive->name());
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
  auto types = SqrtGradInferType(primitive, input_args);
  auto shapes = SqrtGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}
ValuePtr SqrtGradInferValue(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  if (input_args.empty()) {
    return nullptr;
  }

  auto x = input_args[kInputIndex0]->BuildValue();
  auto y = input_args[kInputIndex1]->BuildValue();
  if (x == nullptr) {
    return nullptr;
  }
  if (y == nullptr) {
    return nullptr;
  }
  auto x_tensor = x->cast<tensor::TensorPtr>();
  auto y_tensor = y->cast<tensor::TensorPtr>();

  auto data_size = x_tensor->DataSize();
  auto dtype = x_tensor->data_type();
  auto shape = SqrtGradInferShape(prim, input_args)->shape();
  auto result_tensor = std::make_shared<tensor::Tensor>(dtype, shape);  // same shape and dtype
  auto x_datac = x_tensor->data_c();
  auto y_datac = y_tensor->data_c();
  auto result_datac = result_tensor->data_c();
  switch (dtype) {
    case kNumberTypeInt8: {
      ImpleSqrtGrad<int8_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeInt16: {
      ImpleSqrtGrad<int16_t>(x_datac, y_datac, result_datac, data_size);
    }
    case kNumberTypeInt32: {
      ImpleSqrtGrad<int32_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeInt64: {
      ImpleSqrtGrad<int64_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeUInt8: {
      ImpleSqrtGrad<uint8_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeUInt16: {
      ImpleSqrtGrad<uint16_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeUInt32: {
      ImpleSqrtGrad<uint32_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeUInt64: {
      ImpleSqrtGrad<uint64_t>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeFloat16: {
      ImpleSqrtGrad<float16>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeFloat32: {
      ImpleSqrtGrad<float>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    case kNumberTypeFloat64: {
      ImpleSqrtGrad<double>(x_datac, y_datac, result_datac, data_size);
      break;
    }
    default: {
      MS_EXCEPTION(TypeError) << "SqrtGrad unsupported data type: " << x_tensor->ToString();
    }
  }
  return result_tensor;
}
REGISTER_PRIMITIVE_EVAL_IMPL(SqrtGrad, prim::kPrimSqrtGrad, SqrtGradInfer, SqrtGradInferValue, true);
}  // namespace ops
}  // namespace mindspore
