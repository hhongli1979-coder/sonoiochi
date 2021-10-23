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

#include "ops/mod.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace{
template <typename T>
void ImpleMod(void *x, void *y, void *target, size_t size) {
  MS_EXCEPTION_IF_NULL(x);
  MS_EXCEPTION_IF_NULL(y);
  MS_EXCEPTION_IF_NULL(target);
  auto x_data = reinterpret_cast<T *>(x);
  auto y_data = reinterpret_cast<T *>(y);
  auto target_data = reinterpret_cast<T *>(target);
  MS_EXCEPTION_IF_NULL(x_data);
  MS_EXCEPTION_IF_NULL(y_data);
  MS_EXCEPTION_IF_NULL(target_data);
  for (size_t i = 0; i < size; ++i) {
    // target_data[i] = std::complex<T>(x_data[i], y_data[i]);
    target_data[i] = 
  }
}

abstract::ShapePtr ModInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args){
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();
    const int64_t input_num = 2;
    (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
    for (const auto &item : input_args) {
        MS_EXCEPTION_IF_NULL(item);
    }
    return BroadCastInferShape(prim_name, input_args);
}

TypePtr ModInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto op_name = prim->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, input_num,
                                           op_name);
  std::map<std::string, TypePtr> types;
  (void)types.emplace("x", input_args[0]->BuildType());
  (void)types.emplace("y", input_args[1]->BuildType());
  return CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types_with_complex, prim->name());
}
AbstractBasePtr ModInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(ModInferShape(primitive, input_args), ModInferType(primitive, input_args));
}

ValuePtr ModInferValue(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args){
    if (input_args.empty()){
        return nullptr;
    }
    auto x = input_args[kInputIndex0]->BuildValue();
    if (x == nullptr) {
        return nullptr;
    }
    auto x_tensor = x->cast<tensor::TensorPtr>();

    if (x_tensor == nullptr) {
        return nullptr;
    }

    auto y = input_args[kInputIndex1]->BuildValue();
    if (y == nullptr) {
        return nullptr;
    }
    auto y_tensor = y->cast<tensor::TensorPtr>();

    if (y_tensor == nullptr) {
        return nullptr;
    }
    if (x_tensor->data_type() != y_tensor->data_type()) {
    MS_EXCEPTION(TypeError) << "Inputs of Mod should be same, but got " << x_tensor->data_type() << "and "
                            << y_tensor->data_type();
    }
    auto data_size = x_tensor->DataSize();
    auto dtype = x_tensor->data_type();
    auto shape = ModInferShape(prim, input_args);
    auto result_tensor = std::make_shared<tensor::Tensor>(dtype, shape->shape());
    auto x_datac = x_tensor->data_c();
    auto y_datac = y_tensor->data_c();
    auto result_datac = result_tensor->data_c();
    switch (dtype) {
        case kNumberTypeInt8: {
            ImpleMod<int8_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeInt16: {
            ImpleMod<int16_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
         case kNumberTypeInt32: {
            ImpleMod<int32_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeInt64: {
            ImpleMod<int64_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeUInt8: {
            ImpleMod<uint8_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeUInt16: {
            ImpleMod<uint16_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeUInt32: {
            ImpleMod<uint32_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeUInt64: {
            ImpleMod<uint64_t>(x_datac, y_datac, result_datac, data_size);
            break;
        }    
        case kNumberTypeFloat16: {
            ImpleMod<float16>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeFloat32: {
            ImpleMod<float>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeFloat64: {
            ImpleMod<double>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeComplex64: {
            ImpleMod<>(x_datac, y_datac, result_datac, data_size);
            break;
        }
        case kNumberTypeComplex128: {
            ImpleMod<>(x_datac, y_datac, result_datac, data_size);
            break;
        }

        default: {
            MS_EXCEPTION(TypeError) << "Complex unsupported data type: " << real_tensor->ToString();
        }
    }
    return result_tensor

}

}  // namespace
REGISTER_PRIMITIVE_EVAL_IMPL(Mod, prim::kPrimMod, ModInfer, ModInferVlaue, true);
}  // namespace ops
}  // namespace mindspore