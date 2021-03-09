/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/tuple_to_array.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/abstract_value.h"
#include "abstract/param_validator.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
AbstractBasePtr TupleToArrayInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("tuple_to_array_infer", input_args.size(), kEqual, 1, prim_name);
  auto value = input_args[0]->BuildValue();
  MS_EXCEPTION_IF_NULL(value);
  auto type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(type);
  auto value_tuple = value->cast<ValueTuplePtr>()->value();
  auto type_tuple = type->cast<TuplePtr>()->elements();
  auto dtype = type_tuple[0]->type_id();
  for (auto x : type_tuple) {
    CheckAndConvertUtils::CheckTypeSame("value_tuple element type", x, {dtype}, prim_name);
  }
  tensor::TensorPtr tensor;
  ShapeVector tensor_size{static_cast<int64_t>(value_tuple.size())};
  if (dtype == kNumberTypeInt) {
    tensor = std::make_shared<tensor::Tensor>(kNumberTypeInt32, tensor_size);
  } else {
    tensor = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, tensor_size);
  }
  MS_EXCEPTION_IF_NULL(tensor);
  MS_EXCEPTION_IF_NULL(tensor->data_c());
  if (dtype == kNumberTypeInt) {
    auto tensor_data = reinterpret_cast<int32_t *>(tensor->data_c());
    MS_EXCEPTION_IF_NULL(tensor_data);
    for (auto x : value_tuple) {
      auto num = (dtype == kNumberTypeInt) ? GetValue<int32_t>(x) : GetValue<float>(x);
      *tensor_data = num;
      ++tensor_data;
    }
    return tensor->ToAbstract();
  }
  auto tensor_data = reinterpret_cast<float *>(tensor->data_c());
  MS_EXCEPTION_IF_NULL(tensor_data);
  for (auto x : value_tuple) {
    auto num = (dtype == kNumberTypeInt) ? GetValue<int32_t>(x) : GetValue<float>(x);
    *tensor_data = num;
    ++tensor_data;
  }
  return tensor->ToAbstract();
}
// REGISTER_PRIMITIVE_EVAL_IMPL(TupleToArray, prim::kPrimTupleToArray, TupleToArrayInfer);
REGISTER_PRIMITIVE_C(kNameTupleToArray, TupleToArray);
}  // namespace ops
}  // namespace mindspore
