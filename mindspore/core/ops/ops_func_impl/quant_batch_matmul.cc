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

#include "ops/ops_func_impl/quant_batch_matmul.h"
#include "utils/check_convert_utils.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
constexpr size_t kMatSize = 2;
constexpr size_t kInputX1 = 0;
constexpr size_t kInputX2 = 1;
constexpr size_t kInputScale = 2;
constexpr size_t kInputOffset = 3;
constexpr size_t kInputBias = 4;
constexpr size_t kInputTransposeX1 = 5;
constexpr size_t kInputTransposeX2 = 6;
constexpr size_t kInputDtype = 7;
BaseShapePtr QuantBatchMatmulFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                  const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  // auto constexpr kBatchMatmulInputNum = 2;
  // (void)CheckAndConvertUtils::CheckInteger("input num", SizeToLong(input_args.size()), kEqual, kBatchMatmulInputNum,
  //                                          primitive->name());
  auto prim_name = primitive->name();
  auto x1_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputX1]->GetShape());
  auto x2_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputX2]->GetShape());
  if (x1_shape_map.empty()) {
    MS_LOG(EXCEPTION) << "For '" << prim_name
                      << "', input 'X1' must be a Tensor type, but got:" << input_args[kInputX1]->ToString();
  }
  if (x2_shape_map.empty()) {
    MS_LOG(EXCEPTION) << "For '" << prim_name
                      << "', input 'X2' must be a Tensor type, but got:" << input_args[kInputX2]->ToString();
  }

  ValuePtr transpose_a_ptr = input_args[kInputTransposeX1]->GetValue();
  ValuePtr transpose_b_ptr = input_args[kInputTransposeX2]->GetValue();
  bool transpose_a = GetValue<bool>(transpose_a_ptr);
  bool transpose_b = GetValue<bool>(transpose_b_ptr);

  auto x1_shp = x1_shape_map[kShape];
  auto x2_shp = x2_shape_map[kShape];
  if (IsDynamicRank(x1_shp) || IsDynamicRank(x2_shp)) {
    return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
  }

  bool dynamic_shape = IsDynamic(x1_shp) || IsDynamic(x2_shp);
  if (!dynamic_shape) {
    CheckBatchMatmulInputSize(prim_name, "x", x1_shp);
    CheckBatchMatmulInputSize(prim_name, "y", x2_shp);
    CheckBatchMatmulInputWhetherCanBeMul(prim_name, x1_shp, x2_shp, transpose_a, transpose_b);
    CheckBatchMatmulInputWhetherCanBeBroadcast(prim_name, x1_shp, x2_shp);
  }

  ShapeVector ret_shape;
  BatchMatMulMakeShape(&ret_shape, x1_shp, x2_shp, transpose_a, transpose_b, kMatSize);
  return std::make_shared<abstract::Shape>(ret_shape);
}

TypePtr QuantBatchMatmulFuncImpl::InferType(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
  std::map<std::string, TypePtr> types;
  MS_EXCEPTION_IF_NULL(input_args[kInputX1]);
  TypePtr x1_type = input_args[kInputX1]->GetType();
  MS_EXCEPTION_IF_NULL(input_args[kInputX2]);
  TypePtr x2_type = input_args[kInputX2]->GetType();
  (void)types.emplace("x1", x1_type);
  (void)types.emplace("x2", x2_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kInt8}, primitive->name());

  types.clear();
  MS_EXCEPTION_IF_NULL(input_args[kInputScale]);
  TypePtr scale_type = input_args[kInputScale]->GetType();
  (void)types.emplace("scale", scale_type);
  (void)CheckAndConvertUtils::CheckTensorTypeSame(types, {kFloat32, kUInt64}, primitive->name());

  // if (input_args[kInputOffset] == nullptr || input_args[kInputBias] == nullptr) {
  //   return kInt8;
  // } else {
  //   return kFloat16;
  // }

  ValuePtr dtype_ptr = input_args[kInputDtype]->GetValue();
  // ValuePtr transpose_b_ptr = input_args[kInputTransposeX2]->GetValue();
  auto dtype = GetValue<int64_t>(dtype_ptr);
  if (dtype == TypeId::kNumberTypeInt8) {
    return kInt8;
  } else {
    return kFloat16;
  }
  // bool transpose_b = GetValue<bool>(transpose_b_ptr);
}

void QuantBatchMatmulFuncImpl::CheckBatchMatmulInputWhetherCanBeMul(const std::string &name,
                                                                    const ShapeVector &x1_shape,
                                                                    const ShapeVector &x2_shape, bool transpose_a,
                                                                    bool transpose_b) const {
  ShapeVector x1_mat_shape(x1_shape.end() - SizeToLong(kMatSize), x1_shape.end());
  ShapeVector x2_mat_shape(x2_shape.end() - SizeToLong(kMatSize), x2_shape.end());
  int64_t x1_col = x1_mat_shape[static_cast<size_t>(!transpose_a)];
  int64_t x2_row = x2_mat_shape[static_cast<size_t>(transpose_b)];
  if (std::find(x1_shape.begin(), x1_shape.end(), -1) == x1_shape.end() &&
      std::find(x2_shape.begin(), x2_shape.end(), -1) == x2_shape.end()) {
    if (x1_col != x2_row) {
      MS_EXCEPTION(ValueError) << "For " << name
                               << ", the row of the input 'y' should be same as the col of the input 'x', with x shape "
                               << x1_shape << "(transpose_a=" << transpose_a << "), y shape " << x2_shape
                               << "(transpose_b=" << transpose_b << ")";
    }
  }
}

void QuantBatchMatmulFuncImpl::BatchMatMulMakeShape(ShapeVector *output, const ShapeVector xshp, const ShapeVector yshp,
                                                    bool transpose_a, bool transpose_b, size_t offset) const {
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
  output->push_back(xshp[x1_offset + (transpose_a ? 1 : 0)]);
  output->push_back(yshp[x2_offset + (transpose_b ? 0 : 1)]);
  return;
}

void QuantBatchMatmulFuncImpl::CheckBatchMatmulInputSize(const std::string &op_name, const std::string &input_name,
                                                         const ShapeVector &shape) const {
  constexpr size_t dim_limit = 2;
  if (shape.size() < dim_limit) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the input '" << input_name
                             << "' must be a 2D or higher dimensional Tensor, but got " << shape.size() << "D shape "
                             << shape;
  }
}

void QuantBatchMatmulFuncImpl::CheckBatchMatmulInputWhetherCanBeBroadcast(const std::string &name,
                                                                          const ShapeVector &x1_shape,
                                                                          const ShapeVector &x2_shape) const {
  ShapeVector x1_batch(x1_shape.begin(), x1_shape.end() - SizeToLong(kMatSize));
  ShapeVector x2_batch(x2_shape.begin(), x2_shape.end() - SizeToLong(kMatSize));
  if (x1_batch == x2_batch) {
    return;
  }

  size_t min_size = std::min(x1_batch.size(), x2_batch.size());
  for (int64_t i = 0; i < SizeToLong(min_size); ++i) {
    auto x = *(x1_batch.rbegin() + i);
    auto y = *(x2_batch.rbegin() + i);
    if (x != 1 && y != 1 && x != y) {
      MS_EXCEPTION(ValueError) << "For " << name
                               << ", one of the input's batch dim must be equal to another input's peer batch dim, or "
                                  "be equal to 1, or be empty, but got "
                               << x << " and " << y << ", with x shape " << x1_shape << ", y shape " << x2_shape;
    }
  }
}

}  // namespace ops
}  // namespace mindspore
