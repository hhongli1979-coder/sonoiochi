/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/inner_unique.h"

#include <cstdint>
#include <functional>
#include <numeric>
#include <utility>
#include <string>
#include <set>

#include "include/common/utils/utils.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
ShapeArray InnerUniqueFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto ComputeNumOfTensor = [](const ShapeVector &shape) -> int64_t {
    auto num = std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<int64_t>());
    return num;
  };
  const auto &input_shape = input_infos.at(kIndex0)->GetShape();
  auto input_num =
    input_infos.at(kIndex0)->IsDynamic() ? abstract::Shape::kShapeDimAny : ComputeNumOfTensor(input_shape);
  std::vector<int64_t> value_shape{input_num};

  auto return_inverse_opt = input_infos.at(kIndex2)->GetScalarValue<bool>();
  std::vector<int64_t> inverse_shape{abstract::Shape::kShapeRankAny};
  if (MS_LIKELY(return_inverse_opt.has_value())) {
    auto return_inverse = return_inverse_opt.value();
    inverse_shape = return_inverse ? input_shape : std::vector<int64_t>{0};
  }

  return {std::move(value_shape), std::move(inverse_shape)};
}

TypeIdList InnerUniqueFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  const auto &input_type = input_infos.at(kIndex0)->GetType();
  return {input_type, kNumberTypeInt64};
}
}  // namespace ops
}  // namespace mindspore
