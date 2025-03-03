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

#include "infer/ops_func_impl/multilabel_soft_margin_loss.h"
#include <algorithm>
#include "ops_utils/op_utils.h"
#include "ops_utils/op_constants.h"

namespace mindspore::ops {
ShapeArray MultilabelSoftMarginLossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                        const InferInfoPtrList &input_infos) const {
  auto input_shape = input_infos[kInputIndex0]->GetShape();
  auto target_shape = input_infos[kInputIndex1]->GetShape();

  auto reduction = input_infos[kInputIndex3]->GetScalarValue<int64_t>();
  ShapeVector reduction_shape = {};
  if (!(reduction.has_value() && static_cast<Reduction>(reduction.value()) == Reduction::NONE)) {
    return {reduction_shape};
  }

  if (input_infos[kInputIndex0]->IsDynamicRank() || input_infos[kInputIndex1]->IsDynamicRank()) {
    return {ShapeVector{-2}};
  }

  if (input_shape.size() != target_shape.size()) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << ", shape of inputs should be the same, but get shape of input[0] : " << input_shape
                             << " , shape of input[1] : " << target_shape << " .";
  }

  auto output_shape = input_shape;
  if (input_infos[kInputIndex0]->IsDynamic() || input_infos[kInputIndex1]->IsDynamic()) {
    for (size_t idx = 0; idx < output_shape.size(); ++idx) {
      output_shape[idx] = (output_shape[idx] == -1) ? target_shape[idx] : output_shape[idx];
    }
    return {output_shape};
  }

  // broadcast
  for (size_t idx = 0; idx < output_shape.size(); ++idx) {
    output_shape[idx] = (output_shape[idx] == 1) ? target_shape[idx] : output_shape[idx];
    if (output_shape[idx] != target_shape[idx] && target_shape[idx] != 1) {
      MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                               << ", shape of inputs should be the same, but get shape of input[0] : " << input_shape
                               << " , shape of input[1] : " << target_shape << " .";
    }
  }

  (void)std::transform(output_shape.begin(), output_shape.end() - 1, std::back_inserter(reduction_shape), LongToSize);
  return {reduction_shape};
}

std::vector<TypeId> MultilabelSoftMarginLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[kInputIndex0]->GetType();
  return {input_type};
}
}  // namespace mindspore::ops
