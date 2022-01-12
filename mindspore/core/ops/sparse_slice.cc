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

#include <set>
#include <vector>
#include <memory>
#include "ops/sparse_slice.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
  
namespace {
abstract::TupleShapePtr SparseSliceInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);  
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  if (!input_args[0]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "Input[0] only support tensor!";
  }

  std::vector<std::vector<int64_t>> input_indices;
  std::vector<std::vector<int64_t>> input_values;
  // get indices value
  std::vector<int64_t> tmp_indices;
  auto input_indice = input_arg[0]->BuildValue();    // 指向value的一个指针
  if (input_indice->isa<tensor::Tensor>()) {
    tmp_indices = CheckAndConvertUtils::CheckTensorIntValue("slice args value", input_indice, prim_name);
  } else {
    tmp_indices = CheckAndConvertUtils::CheckTupleInt("slice args value", input_value, prim_name);
  }
  (void)input_indices.emplace_back(tmp_indices);

  // get start and size value
  for (size_t i = 3; i <= 4; ++i) {
    std::vector<int64_t> tmp_input;
    auto input_value = input_args[i]->BuildValue();
    if (input_value->isa<tensor::Tensor>()) {
      tmp_input = CheckAndConvertUtils::CheckTensorIntValue("slice args value", input_value, prim_name);
    } else {
      tmp_input = CheckAndConvertUtils::CheckTupleInt("slice args value", input_value, prim_name);
    }
    (void)input_values.emplace_back(tmp_input);
  }
  
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto start_v = input_values[0];
  auto size_v = input_values[1];
  int64_t count = 0;
  std::vector<int64_t> y;
  for (size_t i = 0; i <= input_shape.size(); ++i) {
    low = start_v[0] + size_v[0];
    high =  start_v[1] + size_v[1];
    indice = input_indices[i];
    indice1 = indice[0];
    indice2 = indice[1];
    int64_t *temp_dim = input_indices[i];
    if ((start_v[0] <= indice1 <= low) && (start_v[1] <= indice2 <= high)) {
      count = count + 1;
      y.emplace_back(temp_dim);
    }
  }
  auto y_indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(y->BuildShape())[kShape];
  auto y_values_shape = y_indices_shape[0];
  auto y_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape];
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{y_indices_shape, y_values_shape, y_shape});
}

TuplePtr SparseSliceInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = prim->name();
  const std::set<TypePtr> valid_types = {kInt64, kInt32};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices", input_args[kInputIndex0]->BuildType(), {kInt64},
                                                   op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("values", input_args[kInputIndex1]->BuildType(), valid_types,
                                                   op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("shape", input_args[kInputIndex2]->BuildType(), {kInt64},
                                                   op_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("start", input_args[kInputIndex3]->BuildType(), {kInt64},
                                                   op_name);                                                   
  (void)CheckAndConvertUtils::CheckTensorTypeValid("size", input_args[kInputIndex4]->BuildType(), {kInt64},
                                                   op_name);
                                                   
  auto type = input_args[1]->BuildType()->cast<TensorTypePtr>()->element();
  auto values_type = input_args[0]->BuildType()->cast<TensorTypePtr>()->element();
  return std::make_shared<Tuple>(std::vector<TypePtr>{type, values_type, type});
}
}

AbstractBasePtr SparseSliceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                   const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto output_types = SparseSliceInferShape(primitive, input_args);
  auto output_shapes = SparseSliceInferType(primitive, input_args);
  return abstract::MakeAbstract(output_types, output_shapes);
}

REGISTER_PRIMITIVE_EVAL_IMPL(SparseSlice, prim::kPrimSparseSlice, SparseSliceInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore