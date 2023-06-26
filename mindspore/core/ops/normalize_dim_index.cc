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

#include "ops/normalize_dim_index.h"

#include <vector>
#include <string>
#include <algorithm>
#include <memory>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "include/common/utils/utils.h"
#include "mindapi/src/helper.h"
#include "normalize_tuple_index.h"
#include "mindspore/core/ops/structure_ops.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(NormalizeDimIndex, BaseOperator);
AbstractBasePtr NormalizeDimIndexInferInner(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();
  const size_t inputs_size = 3;
  CheckArgsSize(op_name, input_args, inputs_size);
  const AbstractBasePtr &data_abs = input_args[kIndex0];
  const AbstractBasePtr &dim_index_abs = input_args[kIndex1];
  const AbstractBasePtr &expand_dims_cnt_abs = input_args[kIndex2];
  ShapeVector data_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(data_abs->BuildShape())[kShape];
  if (IsDynamicRank(data_shape) || !IsValueKnown(dim_index_abs->BuildValue()) ||
      !IsValueKnown(expand_dims_cnt_abs->BuildValue())) {
    return std::make_shared<abstract::AbstractScalar>(kInt64);
  }
  auto index_i_val = GetValue<int64_t>(dim_index_abs->BuildValue());
  auto expand_dims_cnt = GetValue<int64_t>(expand_dims_cnt_abs->BuildValue());
  auto tuple_index_types = GetValue<std::vector<int64_t>>(primitive->GetAttr(ops::kTupleIndexTypes));
  data_shape.resize(data_shape.size() + expand_dims_cnt);
  size_t normalize_dim_index =
    ops::NormalizeTupleIndex::NormalizeDimIndex(data_shape, static_cast<size_t>(index_i_val), tuple_index_types);
  return std::make_shared<abstract::AbstractScalar>(SizeToLong(normalize_dim_index));
}

class MIND_API NormalizeDimIndexInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return NormalizeDimIndexInferInner(primitive, input_args)->BuildShape();
  }

  TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) const override {
    return NormalizeDimIndexInferInner(prim, input_args)->BuildType();
  }

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &engine, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override {
    return NormalizeDimIndexInferInner(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(NormalizeDimIndex, prim::kPrimNormalizeDimIndex, NormalizeDimIndexInfer, false);
}  // namespace ops
}  // namespace mindspore
