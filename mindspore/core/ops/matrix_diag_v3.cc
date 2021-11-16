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

#include <string>
#include <algorithm>
#include <memory>
#include <map>
#include <set>
#include <vector>
#include "ops/matrix_diag_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 1000000;
abstract::ShapePtr MatrixDiagV3InferShape(const PrimitivePtr &primitive,
const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const int64_t com_num3 = 1;

  //get shape and check rank
  auto k_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto row_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto col_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  auto k_rank = SizeToLong(k_shape.size());
  auto row_rank = SizeToLong(row_shape.size());
  auto col_rank = SizeToLong(col_shape.size());
  CheckAndConvertUtils::CheckInteger("row_rank", row_rank, kEqual, com_num3, prim_name);
  CheckAndConvertUtils::CheckInteger("col_rank", col_rank, kEqual, com_num3, prim_name);
  CheckAndConvertUtils::CheckInRange<int64_t>("k_rank", k_rank, kIncludeBoth, {com_num3, 2}, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rank = x_shape.size();
  CheckAndConvertUtils::CheckInteger("x_rank", SizeToLong(rank), kGreaterEqual, com_num3, prim_name);

  if (input_args[1]->isa<abstract::AbstractTensor>() && !input_args[1]->BuildValue()->isa<AnyValue>() &&
      !input_args[1]->BuildValue()->isa<None>()) {
      //get k val
      auto k = input_args[1]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(k);
      auto k_value_ptr = k->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      auto k_tensor = k_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor);
      auto k_val = reinterpret_cast<int *>(k_tensor->data_c());
      int k_val_size =
        std::accumulate(k_tensor->shape().begin(), k_tensor->shape().end(), 1, std::multiplies<int>());

      //get row val
      auto row = input_args[2]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(row);
      auto row_value_ptr = row->BuildValue();
      MS_EXCEPTION_IF_NULL(row_value_ptr);
      auto row_tensor = row_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(row_tensor);
      auto row_ptr = reinterpret_cast<int *>(row_tensor->data_c());
      int64_t row_val = static_cast<int64_t>(*row_ptr);

      //get col val
      auto col = input_args[3]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(col);
      auto col_value_ptr = col->BuildValue();
      MS_EXCEPTION_IF_NULL(col_value_ptr);
      auto col_tensor = col_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(col_tensor);
      auto col_ptr = reinterpret_cast<int *>(col_tensor->data_c());
      int64_t col_val = static_cast<int64_t>(*col_ptr);

      //calculate out_shape
      std::vector<int64_t> out_shape;
      if(k_val_size == 1 || k_val[0] == k_val[1])
      {
        (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-1);
      }
      else
      {
        (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);
      }
      out_shape.push_back(row_val);
      out_shape.push_back(col_val);

      return std::make_shared<abstract::Shape>(out_shape);
    } else {
      ShapeVector out_shape = {abstract::Shape::SHP_ANY};
      ShapeVector infer_shape_min = {0};
      ShapeVector infer_shape_max = {MAX_LEN};
      return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
}

TypePtr MatrixDiagV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 3);
  auto padding_value = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 4);

  (void)abstract::CheckDtypeSame(prim_name, x, padding_value);
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  if (!x_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s "
                            << " input must be tensor type but got " << x_type->ToString();
  }

  std::map<std::string, TypePtr> k_type;
  const std::set<TypePtr> valid_type = {kInt32};
  (void)k_type.emplace("k_type", input_args[1]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(k_type, valid_type, prim_name);

  std::map<std::string, TypePtr> row_type;
  (void)row_type.emplace("row_type", input_args[2]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(row_type, valid_type, prim_name);

  std::map<std::string, TypePtr> col_type;
  (void)col_type.emplace("col_type", input_args[3]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(col_type, valid_type, prim_name);

  return x_type;
}

}  // namespace


AbstractBasePtr MatrixDiagV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 5;
  (void)CheckAndConvertUtils::CheckInteger("input size",
  SizeToLong(input_args.size()), kEqual, input_num, primitive->name());
  for(const auto &item : input_args)
  {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = MatrixDiagV3InferType(primitive, input_args);
  auto infer_shape = MatrixDiagV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);

  }
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixDiagV3, prim::kPrimMatrixDiagV3,MatrixDiagV3Infer,nullptr,true);
}  // namespace ops
}  // namespace mindspore
