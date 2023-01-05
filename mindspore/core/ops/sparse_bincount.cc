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

#include <string>
#include <algorithm>
#include <memory>
#include <map>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include "ops/sparse_bincount.h"

namespace mindspore {
namespace ops {
using mindspore::abstract::AbstractTensor;
using mindspore::abstract::AbstractTuple;

void SparseBincount::Init(bool binary_output, int64_t minlength, int64_t maxlength) {
  set_binary_output(binary_output);
  set_minlength(minlength);
  set_maxlength(maxlength);
}

void SparseBincount::set_binary_output(bool binary_output) {
  (void)AddAttr(kAttrBinaryOutput, api::MakeValue(binary_output));
}
bool SparseBincount::get_binary_output() const { return GetValue<bool>(GetAttr(kAttrBinaryOutput)); }

void SparseBincount::set_minlength(const int64_t &minlength) {
  (void)AddAttr(kAttrMinLength, api::MakeValue(minlength));
}

int64_t SparseBincount::get_minlength() const { return GetValue<int64_t>(GetAttr(kAttrMinLength)); }

void SparseBincount::set_maxlength(const int64_t &maxlength) {
  (void)AddAttr(kAttrMaxLength, api::MakeValue(maxlength));
}

int64_t SparseBincount::get_maxlength() const { return GetValue<int64_t>(GetAttr(kAttrMaxLength)); }

AbstractBasePtr SparseBincountInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                             const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const auto prim_name = primitive->name();
  for (auto item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const int64_t kInputNum = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, prim_name);
  const std::set<TypePtr> values_valid_types = {kInt32, kInt64};
  const std::set<TypePtr> weights_valid_types = {kInt32, kInt64, kFloat32, kFloat64};
  const std::set<TypePtr> axis_valid_types = {kInt32};
  auto values_type = input_args[kInputIndex0]->BuildType();
  auto weights_type = input_args[kInputIndex1]->BuildType();
  auto axis_type = input_args[kInputIndex2]->BuildType();
  auto weights_ptr = abstract::CheckArg<abstract::AbstractTensor>(prim_name, input_args, 2);

  (void)CheckAndConvertUtils::CheckTensorTypeValid("values", values_type, values_valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("weights", weights_type, weights_valid_types, prim_name);
  (void)CheckAndConvertUtils::CheckTensorTypeValid("axis", axis_type, axis_valid_types, prim_name);

  auto values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  //auto dense_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  auto axis_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];

  ShapeVector values_shape_ = {-1};
  ShapeVector values_min_shape = {1};
  ShapeVector values_max_shape = {values_shape[0] * values_shape[1]};
  //ShapeVector dense_shape_shape_ = {-1};
  //ShapeVector dense_shape_min_shape = {1};
  //ShapeVector dense_shape_max_shape = {2};
  ShapeVector axis_shape_ = {-1};
  ShapeVector axis_min_shape = {1};
  ShapeVector axis_max_shape = {1};

  auto out_indices = std::make_shared<abstract::AbstractTensor>(
    kInt64, std::make_shared<mindspore::abstract::Shape>(values_shape_, values_min_shape, values_max_shape));
  auto out_values = std::make_shared<abstract::AbstractTensor>(
    weights_ptr->element()->BuildType(),
    std::make_shared<mindspore::abstract::Shape>(values_shape_, values_min_shape, values_max_shape));
  auto out_dense_shape = std::make_shared<abstract::AbstractTensor>(
    kInt64,
    std::make_shared<mindspore::abstract::Shape>(values_shape_, values_min_shape, values_max_shape));
  AbstractBasePtrList ret = {out_indices, out_values, out_dense_shape};
  return std::make_shared<abstract::AbstractTuple>(ret);
}

MIND_API_OPERATOR_IMPL(SparseBincount, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(SparseBincount, prim::kPrimSparseBincount, SparseBincountInfer,
                             nullptr, true);
}  // namespace ops
}  // namespace mindspore