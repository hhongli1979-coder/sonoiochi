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

#include "ops/grad/layer_norm_grad.h"
#include <string>
#include <memory>
#include <bitset>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void LayerNormGrad::Init(int64_t begin_norm_axis, int64_t begin_params_axis) {
  set_begin_norm_axis(begin_norm_axis);
  set_begin_params_axis(begin_params_axis);
}
void LayerNormGrad::set_begin_norm_axis(int64_t begin_norm_axis) {
  CheckAndConvertUtils::CheckInteger(kBeginNormAxis, begin_norm_axis, kGreaterEqual, 0, this->name());
  this->AddAttr(kBeginNormAxis, MakeValue(begin_norm_axis));
}
void LayerNormGrad::set_begin_params_axis(int64_t begin_params_axis) {
  CheckAndConvertUtils::CheckInteger(kBeginParamsAxis, begin_params_axis, kGreaterEqual, 0, this->name());
  this->AddAttr(kBeginParamsAxis, MakeValue(begin_params_axis));
}
int64_t LayerNormGrad::get_begin_norm_axis() const {
  auto value_ptr = GetAttr(kBeginNormAxis);
  return GetValue<int64_t>(value_ptr);
}
int64_t LayerNormGrad::get_begin_params_axis() const {
  auto value_ptr = GetAttr(kBeginParamsAxis);
  return GetValue<int64_t>(value_ptr);
}

REGISTER_PRIMITIVE_C(kNameLayerNormGrad, LayerNormGrad);
}  // namespace ops
}  // namespace mindspore
