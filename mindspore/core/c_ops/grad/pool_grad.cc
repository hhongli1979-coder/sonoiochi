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

#include "c_ops/grad/pool_grad.h"
#include "c_ops/op_utils.h"

namespace mindspore {
namespace cops {
void PoolGrad::Init(const std::vector<int64_t> &ksize, const std::vector<int64_t> &strides, const PadMode &padding,
                    const Format &data_format) {
  this->set_ksize(ksize);
  this->set_strides(strides);
  this->set_padding(padding);
  this->set_data_format(data_format);
}

void PoolGrad::set_ksize(const std::vector<int64_t> &ksize) { this->AddAttr(kKsize, MakeValue(ksize)); }

void PoolGrad::set_strides(const std::vector<int64_t> &strides) { this->AddAttr(kStrides, MakeValue(strides)); }

void PoolGrad::set_padding(const PadMode &padding) {
  int64_t swi = padding;
  this->AddAttr(kPadding, MakeValue(swi));
}

void PoolGrad::set_data_format(const Format &data_format) {
  int64_t swi = data_format;
  this->AddAttr(kDataFormat, MakeValue(swi));
}

std::vector<int64_t> PoolGrad::get_ksize() const {
  auto value_ptr = GetAttr(kKsize);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> PoolGrad::get_strides() const {
  auto value_ptr = GetAttr(kStrides);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

PadMode PoolGrad::get_padding() const {
  auto value_ptr = GetAttr(kPadding);
  return PadMode(GetValue<int64_t>(value_ptr));
}

Format PoolGrad::get_data_format() const {
  auto value_ptr = GetAttr(kDataFormat);
  return Format(GetValue<int64_t>(value_ptr));
}
REGISTER_PRIMITIVE_C(kNamePoolGrad, PoolGrad);
}  // namespace cops
}  // namespace mindspore
