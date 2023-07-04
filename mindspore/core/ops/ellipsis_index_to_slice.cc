/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/ellipsis_index_to_slice.h"

#include <vector>
#include <string>
#include <algorithm>
#include <memory>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "include/common/utils/utils.h"
#include "mindapi/src/helper.h"
#include "mindspore/core/ops/structure_ops.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(EllipsisIndexToSlice, BaseOperator);

AbstractBasePtr NormalizeEllipsisIndex(const ShapeVector &data_shape,
                                       const std::vector<int64_t> &tuple_index_types) {
  const size_t max_indices_num = 8;
  size_t ellipse_position = 0;
  size_t not_ellipse_occupy_dims = 0;
  for (size_t i = 0; i < max_indices_num; i++) {
    if (tuple_index_types[i] == kMetaTypeEllipsis) {
      ellipse_position = i;
    } else if (tuple_index_types[i] != kTypeUnknown) {
      not_ellipse_occupy_dims += 1;
    }
  }
  AbstractBasePtr abs_any_tensor = std::make_shared<abstract::AbstractTensor>(
    kInt64, std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeDimAny})));
  auto abs_any_tensor_tuple = std::make_shared<abstract::AbstractTuple>(
    abstract::AbstractBasePtrList{abs_any_tensor, abs_any_tensor, abs_any_tensor});
  if (IsDynamicRank(data_shape)) {
    return abs_any_tensor_tuple;
  }
  size_t ellipsis_range_size = data_shape.size() - not_ellipse_occupy_dims;
  if (std::any_of(data_shape.begin() + ellipse_position, data_shape.begin() + ellipse_position + ellipsis_range_size,
                  [](int64_t x) { return x < 0; })) {
    return abs_any_tensor_tuple;
  }
  auto abs_tensor = std::make_shared<abstract::AbstractTensor>(
    kInt64, std::make_shared<abstract::Shape>(std::vector<int64_t>{SizeToLong(ellipsis_range_size)}));
  return std::make_shared<abstract::AbstractTuple>(
    abstract::AbstractBasePtrList({abs_tensor, abs_tensor, abs_tensor}));
}

AbstractBasePtr EllipsisIndexToSliceInferInner(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) {
  const AbstractBasePtr &data_abs = input_args[kIndex0];
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(data_abs->BuildShape());
  auto data_shape = shape_map[kShape];
  auto tuple_index_types = GetValue<std::vector<int64_t>>(primitive->GetAttr(ops::kTupleIndexTypes));
  return NormalizeEllipsisIndex(data_shape, tuple_index_types);
}

class MIND_API EllipsisIndexToSliceInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return EllipsisIndexToSliceInferInner(primitive, input_args)->BuildShape();
  }

  TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const override {
    return EllipsisIndexToSliceInferInner(prim, input_args)->BuildType();
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return EllipsisIndexToSliceInferInner(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(EllipsisIndexToSlice, prim::kPrimEllipsisIndexToSlice, EllipsisIndexToSliceInfer,
                                 false);
}  // namespace ops
}  // namespace mindspore
