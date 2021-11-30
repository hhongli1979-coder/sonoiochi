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
#include "ops/matrix_diag_part_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixDiagPartV3InferShape(const PrimitivePtr &primitive,
const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const int64_t com_num = 1;

  auto k_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto k_rank = SizeToLong(k_shape.size());
  CheckAndConvertUtils::CheckInRange<int64_t>("k_rank", k_rank, kIncludeBoth, {com_num, 2}, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rank = SizeToLong(x_shape.size());
  CheckAndConvertUtils::CheckInteger("x_rank", rank, kGreaterEqual, 2, prim_name);

  int64_t row = x_shape[rank - 2];
  int64_t col = x_shape[rank - 1];

  if (input_args[1]->isa<abstract::AbstractTensor>()) {
    if(input_args[1]->BuildValue()->isa<tensor::Tensor>()){
      auto k = input_args[1]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(k);
      auto k_value_ptr = k->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      auto k_tensor = k_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor);
      auto k_val = reinterpret_cast<int *>(k_tensor->data_c());
      int k_val_size =
        std::accumulate(k_tensor->shape().begin(), k_tensor->shape().end(), 1, std::multiplies<int>());
      CheckAndConvertUtils::CheckInRange<int64_t>("k_size", k_val_size, kIncludeBoth, {com_num, 2}, prim_name);

      std::vector<int64_t> out_shape;
      (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);

      int64_t max_diag_len = 0;

      if(k_val_size == 1 || k_val[0] == k_val[1])
      {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row, col}, prim_name);
        max_diag_len = std::min(row + std::min(k_val[0], 0), col + std::min(-k_val[0], 0));
        out_shape.push_back(max_diag_len);
      } else {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row, col}, prim_name);
        CheckAndConvertUtils::CheckInRange<int64_t>("k[1]", k_val[1], kIncludeNeither, {-row, col}, prim_name);
        if(!(k_val[0] <= k_val[1])){
          MS_EXCEPTION(ValueError) << "For " << prim_name <<", k[0] must not be greater than k[1].";
        }
        max_diag_len = std::min(row + std::min(k_val[1], 0), col + std::min(-k_val[0], 0));
        out_shape.push_back(k_val[1]-k_val[0]+1);
        out_shape.push_back(max_diag_len);
      }

      return std::make_shared<abstract::Shape>(out_shape);
    }

    std::vector<int64_t> out_shape;
    std::vector<int64_t> infer_shape_min;
    std::vector<int64_t> infer_shape_max;
    for (int64_t i = 0; i < rank; i++) {
      infer_shape_min.push_back(0);
    }
    (void)out_shape.insert(infer_shape_max.end(), x_shape.begin(), x_shape.end()-2);
    (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);
    auto maxShape = *max_element(x_shape.begin(), x_shape.end());
    out_shape.push_back(-2);
    out_shape.push_back(-1);
    infer_shape_max.push_back(maxShape);
    infer_shape_max.push_back(maxShape);
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
  MS_EXCEPTION(TypeError) << "For " << prim_name << ", input k must be tensor.";
}

TypePtr MatrixDiagPartV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  auto x=CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto padding_value = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);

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

  return x_type;
}

}  // namespace


AbstractBasePtr MatrixDiagPartV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input size",
  SizeToLong(input_args.size()), kEqual, input_num, primitive->name());
  for(const auto &item : input_args)
  {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = MatrixDiagPartV3InferType(primitive, input_args);
  auto infer_shape = MatrixDiagPartV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);

  }
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixDiagPartV3, prim::kPrimMatrixDiagPartV3,MatrixDiagPartV3Infer,nullptr,true);
}  // namespace ops
}  // namespace mindspore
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
#include "ops/matrix_diag_part_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixDiagPartV3InferShape(const PrimitivePtr &primitive,
const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const int64_t com_num = 1;

  auto k_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto k_rank = SizeToLong(k_shape.size());
  CheckAndConvertUtils::CheckInRange<int64_t>("k_rank", k_rank, kIncludeBoth, {com_num, 2}, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rank = SizeToLong(x_shape.size());
  CheckAndConvertUtils::CheckInteger("x_rank", rank, kGreaterEqual, 2, prim_name);

  int64_t row = x_shape[rank - 2];
  int64_t col = x_shape[rank - 1];

  if (input_args[1]->isa<abstract::AbstractTensor>()) {
    if(input_args[1]->BuildValue()->isa<tensor::Tensor>()){
      auto k = input_args[1]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(k);
      auto k_value_ptr = k->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      auto k_tensor = k_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor);
      auto k_val = reinterpret_cast<int *>(k_tensor->data_c());
      int k_val_size =
        std::accumulate(k_tensor->shape().begin(), k_tensor->shape().end(), 1, std::multiplies<int>());
      CheckAndConvertUtils::CheckInRange<int64_t>("k_size", k_val_size, kIncludeBoth, {com_num, 2}, prim_name);

      std::vector<int64_t> out_shape;
      (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);

      int64_t max_diag_len = 0;

      if(k_val_size == 1 || k_val[0] == k_val[1])
      {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row, col}, prim_name);
        max_diag_len = std::min(row + std::min(k_val[0], 0), col + std::min(-k_val[0], 0));
        out_shape.push_back(max_diag_len);
      } else {
        CheckAndConvertUtils::CheckInRange<int64_t>("k[0]", k_val[0], kIncludeNeither, {-row, col}, prim_name);
        CheckAndConvertUtils::CheckInRange<int64_t>("k[1]", k_val[1], kIncludeNeither, {-row, col}, prim_name);
        if(!(k_val[0] <= k_val[1])){
          MS_EXCEPTION(ValueError) << "For " << prim_name <<", k[0] must not be greater than k[1].";
        }
        max_diag_len = std::min(row + std::min(k_val[1], 0), col + std::min(-k_val[0], 0));
        out_shape.push_back(k_val[1]-k_val[0]+1);
        out_shape.push_back(max_diag_len);
      }

      return std::make_shared<abstract::Shape>(out_shape);
    }

    std::vector<int64_t> out_shape;
    std::vector<int64_t> infer_shape_min;
    std::vector<int64_t> infer_shape_max;
    for (int64_t i = 0; i < rank; i++) {
      infer_shape_min.push_back(0);
    }
    (void)out_shape.insert(infer_shape_max.end(), x_shape.begin(), x_shape.end()-2);
    (void)out_shape.insert(out_shape.end(), x_shape.begin(), x_shape.end()-2);
    auto maxShape = *max_element(x_shape.begin(), x_shape.end());
    out_shape.push_back(-2);
    out_shape.push_back(-1);
    infer_shape_max.push_back(maxShape);
    infer_shape_max.push_back(maxShape);
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
  MS_EXCEPTION(TypeError) << "For " << prim_name << ", input k must be tensor.";
}

TypePtr MatrixDiagPartV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  auto x=CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  auto padding_value = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);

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

  return x_type;
}

}  // namespace


AbstractBasePtr MatrixDiagPartV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input size",
  SizeToLong(input_args.size()), kEqual, input_num, primitive->name());
  for(const auto &item : input_args)
  {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = MatrixDiagPartV3InferType(primitive, input_args);
  auto infer_shape = MatrixDiagPartV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);

  }
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixDiagPartV3, prim::kPrimMatrixDiagPartV3,MatrixDiagPartV3Infer,nullptr,true);
}  // namespace ops
}  // namespace mindspore
