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

#include "ops/ops_func_impl/upsample_trilinear3d.h"
#include "ops/ops_func_impl/upsample.h"

namespace mindspore {
namespace ops {
const size_t image_rank = 5;
const size_t size_ele_num = 3;
BaseShapePtr UpsampleTrilinear3DFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  return UpsampleInferShape(primitive, input_args, image_rank, size_ele_num);
}

TypePtr UpsampleTrilinear3DFuncImpl::InferType(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[0]->GetType()->Clone();
}

int32_t UpsampleTrilinear3DFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) const {
  Upsample3DTensorCheck(primitive, input_args[0], image_rank);
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
