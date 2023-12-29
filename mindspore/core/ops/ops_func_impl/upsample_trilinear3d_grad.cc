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

#include "ops/ops_func_impl/upsample_trilinear3d_grad.h"

#include "ops/op_utils.h"
#include "ops/ops_func_impl/upsample.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
const size_t image_rank = 5;
const size_t size_ele_num = 3;
BaseShapePtr UpsampleTrilinear3DGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  std::vector<int64_t> y_shape(image_rank, abstract::Shape::kShapeDimAny);
  auto input_size_array_opt = GetArrayValue<int64_t>(input_args[1]);
  if (input_size_array_opt.has_value()) {
    auto input_size_array = input_size_array_opt.value();
    for (size_t i = 0; i < input_size_array.size(); ++i) {
      if (!input_size_array.IsValueUnknown(i)) {
        y_shape[i] = input_size_array[i];
      }
    }
  }
  return std::make_shared<abstract::Shape>(y_shape);
}

TypePtr UpsampleTrilinear3DGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                   const std::vector<AbstractBasePtr> &input_args) const {
  return input_args[0]->GetType()->Clone();
}

int32_t UpsampleTrilinear3DGradFuncImpl::CheckValidation(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &input_args) const {
  Upsample3DGradCheck(primitive, input_args, image_rank, size_ele_num);
  return OP_CHECK_SUCCESS;
}
}  // namespace ops
}  // namespace mindspore
