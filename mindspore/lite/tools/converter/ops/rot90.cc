/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include "tools/common/tensor_util.h"
#include "tools/converter/ops/rot90.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr auto kRot90k = "k";
constexpr auto kRot90Dims = "dims";
}  // namespace
void Rot90::Prepare(const int64_t k, const std::vector<int64_t> &dims) {
  this->set_k(k);
  this->set_dims(dims);
}

void Rot90::set_k(const int64_t k) { (void)this->AddAttr(kRot90k, MakeValue(k)); }

int64_t Rot90::get_k() const {
  auto value_ptr = GetAttr(kRot90k);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

void Rot90::set_dims(const std::vector<int64_t> &dims) { (void)this->AddAttr(kRot90Dims, MakeValue(dims)); }
std::vector<int64_t> Rot90::get_dims() {
  auto value_ptr = GetAttr(kRot90Dims);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}
}  // namespace lite
}  // namespace mindspore
