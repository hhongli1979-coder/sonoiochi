/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_TRANSFORM_ACL_IR_CONVERT_TYPE_CONVERT_TYPES_OPEN_H_
#define MINDSPORE_CCSRC_TRANSFORM_ACL_IR_CONVERT_TYPE_CONVERT_TYPES_OPEN_H_

#include <string>
#include <memory>
#include "acl/acl_base.h"
#include "transform/acl_ir/convert_utils.h"
#include "custom/tensor.h"
#include "custom/visible.h"

namespace mindspore::transform {
using ApiTensorPtr = std::shared_ptr<ms::Tensor>;
using ApiTensor = ms::Tensor;

BACKEND_API aclTensor *ConvertTensorImpl(const ApiTensor &api_tensor);
inline aclTensor *ConvertType(const ApiTensor &tensor) { return ConvertTensorImpl(tensor); }
inline aclTensor *ConvertType(const std::optional<ApiTensor> &value) {
  if (value.has_value()) {
    return ConvertType(value.value());
  }
  return nullptr;
}

}  // namespace mindspore::transform

#endif  // MINDSPORE_CCSRC_TRANSFORM_ACL_IR_CONVERT_TYPE_CONVERT_TYPES_OPEN_H_
