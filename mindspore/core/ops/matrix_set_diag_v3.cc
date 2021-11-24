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
#include "ops/matrix_set_diag_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixSetDiagV3InferShape(const PrimitivePtr &primitive,
const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();

  const int64_t com_num3 = 1;

  auto k_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto k_rank = SizeToLong(k_shape.size());
  CheckAndConvertUtils::CheckInRange<int64_t>("k_rank", k_rank, kIncludeBoth, {com_num3, 2}, prim_name);

  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto rank = SizeToLong(x_shape.size());
  CheckAndConvertUtils::CheckInteger("x_rank", rank, kGreaterEqual, 2, prim_name);

  auto diagonal_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto diagonal_rank = diagonal_shape.size();

  if (input_args[1]->isa<abstract::AbstractTensor>() && !input_args[1]->BuildValue()->isa<AnyValue>() &&
      !input_args[1]->BuildValue()->isa<None>()) {
      auto k = input_args[2]->cast<abstract::AbstractTensorPtr>();
      MS_EXCEPTION_IF_NULL(k);
      auto k_value_ptr = k->BuildValue();
      MS_EXCEPTION_IF_NULL(k_value_ptr);
      auto k_tensor = k_value_ptr->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(k_tensor);
      auto k_val = reinterpret_cast<int *>(k_tensor->data_c());
      int k_val_size =
        std::accumulate(k_tensor->shape().begin(), k_tensor->shape().end(), 1, std::multiplies<int>());

      if(k_val_size == 1 || k_val[0] == k_val[1])
      {
        CheckAndConvertUtils::CheckInteger("diagonal_rank", SizeToLong(diagonal_rank), kEqual, rank-1, prim_name);
      }
      else
      {
        CheckAndConvertUtils::CheckInteger("diagonal_rank", SizeToLong(diagonal_rank), kEqual, rank, prim_name);
      }
  }

  return std::make_shared<abstract::Shape>(x_shape);
}

TypePtr MatrixSetDiagV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();

  auto x = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto diagonal = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 2);

  (void)abstract::CheckDtypeSame(prim_name, x, diagonal);
  auto x_type = input_args[0]->BuildType();
  MS_EXCEPTION_IF_NULL(x_type);
  if (!x_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s "
                            << " input must be tensor type but got " << x_type->ToString();
  }

  std::map<std::string, TypePtr> k_type;
  const std::set<TypePtr> valid_type = {kInt32};
  (void)k_type.emplace("k_type", input_args[2]->BuildType());
  CheckAndConvertUtils::CheckTensorTypeSame(k_type, valid_type, prim_name);

  return x_type;
}

}  // namespace


AbstractBasePtr MatrixSetDiagV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 3;
  (void)CheckAndConvertUtils::CheckInteger("input size",
  SizeToLong(input_args.size()), kEqual, input_num, primitive->name());
  for(const auto &item : input_args)
  {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = MatrixSetDiagV3InferType(primitive, input_args);
  auto infer_shape = MatrixSetDiagV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);

  }
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixSetDiagV3, prim::kPrimMatrixSetDiagV3,MatrixSetDiagV3Infer,nullptr,true);
}  // namespace ops
}  // namespace mindspore
