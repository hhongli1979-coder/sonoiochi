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

#include "ops/sparse_reduce_sum.h"
#include <map>
#include <string>
#include <set>
#include "ops/op_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
const int64_t MAX_LEN = 1000000;
abstract::ShapePtr SparseReduceSumInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input numbers", input_args.size(), kEqual, 4, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto x_indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto x_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto x_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
  auto reduction_axes_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
  auto x_indices_rank = SizeToLong(x_indices_shape.size());
  auto x_values_rank = SizeToLong(x_values_shape.size());
  auto x_shape_rank = SizeToLong(x_shape_shape.size());
  auto reduction_axes_rank = SizeToLong(reduction_axes_shape.size());
  CheckAndConvertUtils::CheckInteger("x_indices size", x_indices_rank, kEqual, 2, prim_name);
  CheckAndConvertUtils::CheckInteger("x_values size", x_values_rank, kEqual, 1, prim_name);
  CheckAndConvertUtils::CheckInteger("x_shape size", x_shape_rank, kEqual, 1, prim_name);
  CheckAndConvertUtils::CheckInteger("reduction_axes size", reduction_axes_rank, kEqual, 1, prim_name);
  auto keep_dimis_value_ptr = primitive->GetAttr(kKeepDims);
  MS_EXCEPTION_IF_NULL(keep_dimis_value_ptr);
  if (!keep_dimis_value_ptr->isa<BoolImm>()) {
    MS_LOG(EXCEPTION) << "Keep_dims should be Bool.";
  }
  if (input_args[1]->isa<abstract::AbstractTensor>()) {
    if (input_args[1]->BuildValue()->isa<tensor::Tensor>()) {
      std::vector<int64_t> out_shape;
      std::vector<int64_t> out_idx_shape;
      bool keep_dims = GetValue<bool>(keep_dimis_value_ptr);
      auto x_indices_value = input_args[0]->BuildValue();
      auto x_values_value = input_args[1]->BuildValue();
      auto x_shape_value = input_args[2]->BuildValue();
      auto x_shape_value_tensor = x_shape_value->cast<tensor::TensorPtr>();
      auto x_shape_value_data = reinterpret_cast<int64_t *>(x_shape_value_tensor->data_c());
      size_t x_shape_data_size = LongToSize(x_shape_value_tensor->DataSize());
      for (size_t i = 0; i < x_shape_data_size; i++) {
        out_shape.push_back(static_cast<int64_t>(*x_shape_value_data));
        out_idx_shape.push_back(static_cast<int64_t>(*x_shape_value_data));
        ++x_shape_value_data;
      }
      auto reduction_axes_value = input_args[3]->BuildValue();
      auto reduction_axes_value_tensor = reduction_axes_value->cast<tensor::TensorPtr>();
      auto reduction_axes_value_data = reinterpret_cast<int *>(reduction_axes_value_tensor->data_c());
      size_t reduction_axes_data_size = LongToSize(reduction_axes_value_tensor->DataSize());
      for (size_t i = 0; i < reduction_axes_data_size; i++) {
        auto idx = static_cast<int64_t>(*reduction_axes_value_data);
        out_shape[idx] = 1;
        out_idx_shape[idx] = -1;
        ++reduction_axes_value_data;
      }
      if (!keep_dims) {
        for (size_t i = 0; i < x_shape_data_size; i++) {
          auto erase_idx = std::find(out_idx_shape.begin(), out_idx_shape.end(), -1);
          if (erase_idx == out_idx_shape.end()) {
            break;
          }
          (void)out_idx_shape.erase(erase_idx);
        }
        return std::make_shared<abstract::Shape>(out_idx_shape);
      }
      return std::make_shared<abstract::Shape>(out_shape);
    }
    ShapeVector out_shape = {-2};
    ShapeVector infer_shape_min = {0};
    ShapeVector infer_shape_max = {MAX_LEN};
    return std::make_shared<abstract::Shape>(out_shape, infer_shape_min, infer_shape_max);
  }
  MS_EXCEPTION(TypeError) << "For " << prim_name << ", inputa must be tensor.";
}

TypePtr SparseReduceSumInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  auto op_name = prim->name();
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> x_indices_types = {kInt64};
  const std::set<TypePtr> x_values_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kFloat16, kFloat32, kFloat64};
  const std::set<TypePtr> reduction_axes_types = {kInt32};
  auto x_indices_type = input_args[0]->BuildType();
  auto x_values_type = input_args[1]->BuildType();
  auto x_shape_type = input_args[2]->BuildType();
  auto reduction_axes_type = input_args[3]->BuildType();
  CheckAndConvertUtils::CheckTensorTypeValid("x_indices", x_indices_type, x_indices_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("x_values", x_values_type, x_values_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("x_shape", x_shape_type, x_indices_types, prim->name());
  CheckAndConvertUtils::CheckTensorTypeValid("reduction_axes", reduction_axes_type, reduction_axes_types, prim->name());
  return x_values_type;
}
}  // namespace
AbstractBasePtr SparseReduceSumInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  return abstract::MakeAbstract(SparseReduceSumInferShape(primitive, input_args), SparseReduceSumInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseReduceSum, prim::kPrimSparseReduceSum, SparseReduceSumInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
