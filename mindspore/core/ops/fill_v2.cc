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

#include "ops/fill_v2.h"

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "abstract/abstract_value.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
const int64_t MAX_LEN_1 = 10000;
const int64_t MAX_LEN_2 = 100;
const int64_t MAX_LEN_3 = 10;
abstract::ShapePtr FillV2InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto input1 = input_args[kInputIndex0];
  auto input1_value = input1->BuildValue();
  MS_EXCEPTION_IF_NULL(input1_value);
  // 校验第一个输入和第二个输入的形状
  auto input1_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  if (input1_shape.size() != 1) {
    MS_EXCEPTION(ValueError) << "the shape size of the input1 must be equals to 1.";
  }
  auto input2_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape())[kShape];
  if (input2_shape.size() != 0) {
    MS_EXCEPTION(ValueError) << "the shape size of the input2 must be equals to 0.";
  }
  // 推理输出的shape以及对一些输入的shape进行校验
  if (input1->isa<abstract::AbstractTensor>() && !input1->BuildValue()->isa<AnyValue>() &&
      !input1->BuildValue()->isa<None>()) {
    ShapeVector shape_vector;
    auto input1_tensor = input1->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(input1_tensor);
    auto input1_tensor_value = input1_tensor->BuildValue();
    MS_EXCEPTION_IF_NULL(input1_tensor_value);
    auto input1_tensor_value_ptr = input1_tensor_value->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(input1_tensor_value_ptr);
    size_t data_size = input1_tensor_value_ptr->DataSize();
    auto tensor_type = input1_tensor_value_ptr->Dtype();
    if (tensor_type->type_id() == kNumberTypeInt32) {
      auto data_c = reinterpret_cast<int *>(input1_tensor_value_ptr->data_c());
      MS_EXCEPTION_IF_NULL(data_c);
      for (size_t i = 0; i < data_size; i++) {
        shape_vector.push_back(static_cast<int64_t>(*data_c));
        ++data_c;
      }
    } else if (tensor_type->type_id() == kNumberTypeInt64) {
      auto data_c = reinterpret_cast<int64_t *>(input1_tensor_value_ptr->data_c());
      MS_EXCEPTION_IF_NULL(data_c);
      for (size_t i = 0; i < data_size; i++) {
        shape_vector.push_back(static_cast<int64_t>(*data_c));
        ++data_c;
      }
    } else {
      MS_EXCEPTION(TypeError) << "the datatype of the input1 not support, support datatype: int32, int64.";
    }
    size_t shape_vector_size = shape_vector.size();
    for (size_t i = 0; i < shape_vector_size; i++) {
      if (shape_vector[i] <= 0) {
        MS_EXCEPTION(ValueError) << "the data of the input1 must all be greater than 0.";
      }
    }
    // (void)CheckAndConvertUtils::CheckPositiveVector("shape", shape_vector, prim_name);
    return std::make_shared<abstract::Shape>(shape_vector);
  } else {
    const int64_t data_size = SizeToLong(input1_shape[0]);
    if (data_size == 0) {
      MS_EXCEPTION(ValueError) << "the shape size of the input1 must be equals to 1.";
    }
    std::vector<int64_t> out_shape;
    std::vector<int64_t> infer_shape_min;
    std::vector<int64_t> infer_shape_max;
    int64_t max_len;
    if (data_size <= 2) {
      max_len = MAX_LEN_1;
    } else if (data_size <= 4) {
      max_len = MAX_LEN_2;
    } else {
      max_len = MAX_LEN_3;
    }
    for (int64_t i = 0; i < data_size; i++) {
        out_shape.push_back(abstract::Shape::SHP_ANY);
        infer_shape_min.push_back(0);
        infer_shape_max.push_back(static_cast<int>(max_len));

    }
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr FillV2InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();

  // 推理输出的type以及对一些输入的type进行校验，第一个输入(类型)要和第三个输入的类型一致，第二个输入的类型必须是int32或int64

  // 获取第一个输入
  auto input1 = input_args[kInputIndex0];
  auto input1_type = input1->BuildType();
  MS_EXCEPTION_IF_NULL(input1);
  if (input1->isa<abstract::AbstractTensor>()) {
    const std::set<TypePtr> input1_valid_types = {kInt32, kInt64};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("input1 datatype", input1_type, input1_valid_types, prim_name);
  } else {
    MS_EXCEPTION(TypeError) << "the datatype of the input1 not support, support datatype: int32, int64.";
  }

  // 获取第二个输入
  auto input2 = input_args[kInputIndex1];
  auto input2_type = input2->BuildType();
  MS_EXCEPTION_IF_NULL(input2);
  if (input2->isa<abstract::AbstractTensor>()) {
    auto output_valid_types = common_valid_types;
    output_valid_types.insert(kBool);
    (void)CheckAndConvertUtils::CheckTensorTypeValid("output datatype", input2_type, output_valid_types, prim_name);
  } else {
    MS_EXCEPTION(TypeError) << "the datatype of the input2 not support, support datatype: bool, int8, int16, int32, int64, uint8, uint16, uint32, uint64, float16, float32, float64.";
  }
  auto input2_tensor_type = (input2_type->cast<TensorTypePtr>())->element();

  return input2_tensor_type;
}

AbstractBasePtr FillV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  // 定义输入个数并校验
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, input_num, prim_name);
  // 调用FillV2InferType和FillV2InferShape函数得到输出tensor的type和shape
  auto infer_type = FillV2InferType(primitive, input_args);
  auto infer_shape = FillV2InferShape(primitive, input_args);
  // 将输出tensor包装成AbstractTensor
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(FillV2, prim::kPrimFillV2, FillV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore