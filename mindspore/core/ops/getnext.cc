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

#include <set>
#include <string>
#include <vector>
#include <memory>
#include "ops/getnext.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
void GetShapeVector(std::vector<ValuePtr> &shape, std::vector<std::vector<int64_t>> &shape_vec) {
  for (ValuePtr shape_elements : shape) {
    std::vector<ValuePtr> shape_elements_list = shape_elements->cast<ValueListPtr>()->value();
    std::vector<int64_t> shape_vec_item;
    (void)std::transform(std::begin(shape_elements_list), std::end(shape_elements_list),
                         std::back_inserter(shape_vec_item),
                         [](const ValuePtr &e) -> int64_t { return GetValue<int64_t>(e); });
    shape_vec.push_back(shape_vec_item);
  }
}
abstract::AbstractBasePtr GetnextInferShape(const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  ValuePtr shape_attr = primitive->GetAttr("shapes");
  std::vector<ValuePtr> shape = shape_attr->cast<ValueListPtr>()->value();
  auto types = GetValue<std::vector<TypePtr>>(primitive->GetAttr("types"));

  std::vector<std::vector<int64_t>> shape_vec;
  GetShapeVector(shape, shape_vec);

  ValuePtr min_shape_attr = primitive->GetAttr("min_shape");
  ValuePtr max_shape_attr = primitive->GetAttr("max_shape");

  AbstractBasePtrList output;
  if (min_shape_attr != nullptr && max_shape_attr != nullptr) {
    std::vector<ValuePtr> min_shape = min_shape_attr->cast<ValueListPtr>()->value();
    std::vector<ValuePtr> max_shape = max_shape_attr->cast<ValueListPtr>()->value();
    std::vector<std::vector<int64_t>> min_shape_vec;
    std::vector<std::vector<int64_t>> max_shape_vec;
    GetShapeVector(min_shape, min_shape_vec);
    GetShapeVector(max_shape, max_shape_vec);

    for (unsigned i = 0; i < shape_vec.size(); ++i) {
      auto min_max_shape = std::make_shared<abstract::Shape>(shape_vec[i], min_shape_vec[i], max_shape_vec[i]);
      output.push_back(std::make_shared<abstract::AbstractTensor>(types[i], min_max_shape));
    }
    return std::make_shared<abstract::AbstractTuple>(output);
  }
  for (unsigned i = 0; i < shape_vec.size(); ++i) {
    output.push_back(std::make_shared<abstract::AbstractTensor>(types[i], shape_vec[i]));
  }
  return std::make_shared<abstract::AbstractTuple>(output);
}
}  // namespace

AbstractBasePtr GetNextInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  return GetnextInferShape(primitive, input_args);
}
REGISTER_PRIMITIVE_EVAL_IMPL(GetNext, prim::kPrimGetNext, GetNextInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
