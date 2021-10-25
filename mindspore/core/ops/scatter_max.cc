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

#include <set>
#include "ops/scatter_max.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {

abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kGreaterEqual, 3, prim_name);

  CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
  auto x = input_args[0]->BuildShape();
  MS_EXCEPTION_IF_NULL(x);
  auto shape_element = x->cast<abstract::ShapePtr>();
  MS_EXCEPTION_IF_NULL(shape_element);
  return shape_element;
}

TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const std::set<TypePtr> indices_valid_types = {kInt32, kInt64};
  const std::set<TypePtr> update_valid_types = {kTensorType};
  auto indices_type = input_args[0]->BuildType();
  auto update_type = input_args[1]->BuildType();
  (void)CheckAndConvertUtils::CheckTypeValid("update type", update_type, update_valid_types, prim->name());
  (void)CheckAndConvertUtils::CheckTensorTypeValid("indices type", indices_type, indices_valid_types, prim->name());
  return input_args[1]->BuildType();
}
}  // namespace

AbstractBasePtr ScatterMaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args), InferShape(input_args)->shape());
}
REGISTER_PRIMITIVE_C(kNameScatterMax, ScatterMax);
}  // namespace ops
}  // namespace mindspore


def _check_scatter_shape(self, x_shape, indices_shape, updates_shape, prim_name):
    if indices_shape != [-1] and updates_shape and updates_shape != indices_shape + x_shape[1:]:
        raise ValueError(f"For '{prim_name}', "
                         f"updates_shape = indices_shape + x_shape[1:], but got x_shape: {x_shape}, "
                         f"indices_shape: {indices_shape}, updates_shape: {updates_shape}.")


def infer_shape(self, x_shape, indices_shape, updates_shape):
    self._check_scatter_shape(x_shape, indices_shape, updates_shape, self.name)
    return x_shape

def infer_dtype(self, x_dtype, indices_dtype, updates_dtype):
    validator.check_tensor_dtype_valid('indices', indices_dtype, [mstype.int32], self.name)
    args = {"x": x_dtype, "updates": updates_dtype}
    validator.check_tensors_dtypes_same_and_valid(args, mstype.number_type, self.name)
    return x_dtype