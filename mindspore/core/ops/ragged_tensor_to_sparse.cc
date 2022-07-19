/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

 #include "ops/ragged_tensor_to_sparse.h"
#include <map>
#include <string>
#include <set>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {


abstract::TupleShapePtr RaggedTensorToSparseInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
auto rt_nested_splits_shape = input_args[0]->BuildShape();
auto rt_dense_values_shape = input_args[1]->BuildShape();
auto rt_nested_splits_shape_value = CheckAndConvertUtils::ConvertShapePtrToShapeMap(rt_nested_splits_shape)[kShape];
auto rt_dense_values_shape_value = CheckAndConvertUtils::ConvertShapePtrToShapeMap(rt_dense_values_shape)[kShape];

  if (rt_nested_splits_shape_value.size() == 0) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name() << "', Inputs should not be a " << rt_nested_splits_shape_value.size()
                             << " dimensional tensor.";
  }
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{rt_nested_splits_shape,
                                                rt_dense_values_shape, rt_nested_splits_shape});
}


TuplePtr RaggedTensorToSparseInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  const std::set<TypePtr> valid_types = {kBool, kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kFloat16, kFloat32, kFloat64};
  auto sparse_values_type = CheckAndConvertUtils::CheckTensorTypeValid("rt_dense_values", input_args[1]->BuildType(), valid_types, op_name);
  auto sparse_indices_type = kInt64;
  auto sparse_dense_shape_type = kInt64;
  return std::make_shared<Tuple>(std::vector<TypePtr>{sparse_values_type, sparse_indices_type, sparse_dense_shape_type});
}

AbstractBasePtr RaggedTensorToSparseInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto types = RaggedTensorToSparseInferType(primitive, input_args);
  auto shapes = RaggedTensorToSparseInferShape(primitive, input_args);
  return abstract::MakeAbstract(shapes, types);
}

REGISTER_PRIMITIVE_EVAL_IMPL(RaggedTensorToSparse, prim::kPrimRaggedTensorToSparse, RaggedTensorToSparseInfer, nullptr, true);


}  // namespace
}  // namespace ops
}  // namespace mindspore