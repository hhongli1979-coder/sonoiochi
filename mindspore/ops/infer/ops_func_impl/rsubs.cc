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

#include "infer/ops_func_impl/rsubs.h"
#include "ops_utils/op_utils.h"
#include "ops_utils/op_constants.h"

namespace mindspore::ops {
ShapeArray MultilabelSoftMarginLossFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                        const InferInfoPtrList &input_infos) const {
  auto out_shape = input_infos[kInputIndex1]->GetShape();
  return {out_shape};
}

std::vector<TypeId> MultilabelSoftMarginLossFuncImpl::InferType(const PrimitivePtr &primitive,
                                                                const InferInfoPtrList &input_infos) const {
  auto input_type = input_infos[kInputIndex1]->GetDtype();
  return {input_type};
}
}  // namespace mindspore::ops
