/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/matmula8w8.h"
#include <algorithm>
#include <map>
#include <string>
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr size_t kMmA8w8MatSize = 2;
constexpr size_t kMmA8w8InputX1 = 0;
constexpr size_t kMmA8w8InputX2 = 1;
constexpr size_t kMmA8w8InputBias = 2;
constexpr size_t kMmA8w8InputScale = 3;
constexpr size_t kMmA8w8InputTransposeX1 = 4;
constexpr size_t kMmA8w8InputTransposeX2 = 5;
}  // namespace
BaseShapePtr Matmula8w8FuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x1_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kMmA8w8InputX1]->GetShape());
  auto x2_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kMmA8w8InputX2]->GetShape());
  if (x1_shape_map.empty()) {
    MS_LOG(EXCEPTION) << "For '" << prim_name
                      << "', input 'X1' must be a Tensor type, but got:" << input_args[kMmA8w8InputX1]->ToString();
  }
  if (x2_shape_map.empty()) {
    MS_LOG(EXCEPTION) << "For '" << prim_name
                      << "', input 'X2' must be a Tensor type, but got:" << input_args[kMmA8w8InputX2]->ToString();
  }

  ValuePtr transpose_x1_ptr = input_args[kMmA8w8InputTransposeX1]->GetValue();
  ValuePtr transpose_x2_ptr = input_args[kMmA8w8InputTransposeX2]->GetValue();
  bool transpose_x1 = GetValue<bool>(transpose_x1_ptr);
  bool transpose_x2 = GetValue<bool>(transpose_x2_ptr);

  auto x1_shp = x1_shape_map[kShape];
  auto x2_shp = x2_shape_map[kShape];
  if (IsDynamicRank(x1_shp) || IsDynamicRank(x2_shp)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }

  bool dynamic_shape = IsDynamic(x1_shp) || IsDynamic(x2_shp);
  if (!dynamic_shape) {
    CheckBatchMatmulInputSize(prim_name, "x", x1_shp);
    CheckBatchMatmulInputSize(prim_name, "y", x2_shp);
  }

  ShapeVector ret_shape;
  BatchMatMulMakeShape(&ret_shape, x1_shp, x2_shp, transpose_x1, transpose_x2, kMmA8w8MatSize);
  return std::make_shared<abstract::Shape>(ret_shape);
}

TypePtr Matmula8w8FuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  std::map<std::string, TypePtr> types;
  MS_EXCEPTION_IF_NULL(input_args[kMmA8w8InputX1]);
  TypePtr x1_type = input_args[kMmA8w8InputX1]->GetType();
  MS_EXCEPTION_IF_NULL(input_args[kMmA8w8InputX2]);
  TypePtr x2_type = input_args[kMmA8w8InputX2]->GetType();
  (void)types.emplace("x1", x1_type);
  (void)types.emplace("x2", x2_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt8}, primitive->name());

  types.clear();
  MS_EXCEPTION_IF_NULL(input_args[kMmA8w8InputScale]);
  TypePtr scale_type = input_args[kMmA8w8InputScale]->GetType();
  (void)types.emplace("scale", scale_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kUInt64, kInt64}, primitive->name());


  MS_EXCEPTION_IF_NULL(input_args[kMmA8w8InputBias]);
  if (!input_args[kMmA8w8InputBias]->GetType()->isa<TypeNone>()) {
    types.clear();
    (void)types.emplace("bias", input_args[kMmA8w8InputBias]->GetType());
    (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt32}, primitive->name());
  }
  return kFloat16;
}

void Matmula8w8FuncImpl::BatchMatMulMakeShape(ShapeVector *output, const ShapeVector xshp, const ShapeVector yshp,
                                                    bool transpose_x1, bool transpose_x2, size_t offset) const {
  if (xshp.empty() || yshp.empty()) {
    return;
  }
  ShapeVector long_input = xshp.size() > yshp.size() ? xshp : yshp;
  ShapeVector short_input = xshp.size() > yshp.size() ? yshp : xshp;
  size_t size_diff = long_input.size() - short_input.size();
  for (size_t i = 0; i < long_input.size() - offset; i++) {
    if (long_input[i] < 0) {
      output->push_back(abstract::Shape::kShapeDimAny);
    } else if (i >= size_diff) {
      output->push_back(long_input[i] > short_input[i - size_diff] ? long_input[i] : short_input[i - size_diff]);
    } else {
      output->push_back(long_input[i]);
    }
  }
  size_t x1_offset = xshp.size() - offset;
  size_t x2_offset = yshp.size() - offset;
  output->push_back(xshp[x1_offset + (transpose_x1 ? 1 : 0)]);
  output->push_back(yshp[x2_offset + (transpose_x2 ? 0 : 1)]);
  return;
}

void Matmula8w8FuncImpl::CheckBatchMatmulInputSize(const std::string &op_name, const std::string &input_name,
                                                         const ShapeVector &shape) const {
  constexpr size_t dim_limit = 2;
  if (shape.size() < dim_limit) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the input '" << input_name
                             << "' must be a 2D or higher dimensional Tensor, but got " << shape.size() << "D shape "
                             << shape;
  }
}

}  // namespace ops
}  // namespace mindspore
