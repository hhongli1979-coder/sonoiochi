/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <unordered_map>
#include "ops/ops_func_impl/sub.h"
#include "ops/ops_frontend_func_impl.h"

namespace mindspore::ops {
namespace {
template <typename T>
void DivImpl(void *x, void *y, void *result, size_t size) {
  MS_EXCEPTION_IF_NULL(x);
  MS_EXCEPTION_IF_NULL(y);
  MS_EXCEPTION_IF_NULL(result);
  auto x_data = static_cast<T *>(x);
  auto y_data = static_cast<T *>(y);
  auto result_data = static_cast<T *>(result);
  for (size_t i = 0; i < size; ++i) {
    result_data[i] = x_data[i] - y_data[i];
  }
}

using DivFunc = std::function<void(void *, void *, void *, size_t)>;
static std::unordered_map<TypeId, DivFunc> DivFuncMap{
  {kNumberTypeBool, DivImpl<bool>},       {kNumberTypeInt, DivImpl<int>},
  {kNumberTypeInt8, DivImpl<int8_t>},     {kNumberTypeInt16, DivImpl<int16_t>},
  {kNumberTypeInt32, DivImpl<int32_t>},   {kNumberTypeInt64, DivImpl<int64_t>},
  {kNumberTypeUInt, DivImpl<uint>},       {kNumberTypeUInt8, DivImpl<uint8_t>},
  {kNumberTypeUInt16, DivImpl<uint16_t>}, {kNumberTypeUInt32, DivImpl<uint32_t>},
  {kNumberTypeUInt64, DivImpl<uint64_t>}, {kNumberTypeFloat, DivImpl<float>},
  {kNumberTypeFloat16, DivImpl<float16>}, {kNumberTypeFloat32, DivImpl<float>},
  {kNumberTypeFloat64, DivImpl<double>}};
}  // namespace

class SubFrontendFuncImpl : public OpFrontendFuncImpl {
 public:
  ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    SubFuncImpl sub_infer_obj;
    auto result_type = sub_infer_obj.InferType(primitive, input_args);
    auto result_shape = sub_infer_obj.InferShape(primitive, input_args)->cast<abstract::ShapePtr>();
    auto x = input_args[kIndex0]->GetValue();
    auto y = input_args[kIndex1]->GetValue();
    if (x == nullptr || y == nullptr) {
      return nullptr;
    }
    if (x->ContainsValueAny() || y->ContainsValueAny()) {
      return nullptr;
    }
    if (input_args[0]->GetShape()->GetShapeVector() != input_args[1]->GetShape()->GetShapeVector()) {
      return nullptr;
    }
    std::cout << "x========" << x->ToString() << std::endl;
    std::cout << "y========" << y->ToString() << std::endl;
    auto x_tensor = x->cast<tensor::TensorPtr>();
    auto y_tensor = y->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(x_tensor);
    MS_EXCEPTION_IF_NULL(y_tensor);
    auto type_id = result_type->type_id();
    auto result_tensor = std::make_shared<tensor::Tensor>(type_id, result_shape->shape());
    auto data_size = result_tensor->DataSize();
    auto it = DivFuncMap.find(type_id);
    if (it == DivFuncMap.end()) {
      MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                              << "', the supported type is in the list: ['bool', 'int8', 'int16', 'int32', 'int64', "
                                 "'uint8', 'uint16', 'uint32', 'uint64', 'float16', 'float32', 'float64'], but got: "
                              << result_type->ToString() << ".";
    }
    it->second(x_tensor->data_c(), y_tensor->data_c(), result_tensor->data_c(), data_size);
    return result_tensor;
  }
};
REGISTER_PRIMITIVE_FUNCTION_FRONTEND_FUNC_IMPL("Sub", SubFrontendFuncImpl);
}  // namespace mindspore::ops
