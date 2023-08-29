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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_OPS_ROT90_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_OPS_ROT90_H_
#include <vector>
#include <memory>

#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

using mindspore::ops::PrimitiveC;

namespace mindspore {
namespace lite {
constexpr auto kNameRot90 = "Rot90";
class Rot90 : public PrimitiveC {
 public:
  Rot90() : PrimitiveC(kNameRot90) {}
  ~Rot90() = default;
  MS_DECLARE_PARENT(Rot90, PrimitiveC);
  void Prepare(const int64_t k = 1, const std::vector<int64_t> &dims = {0, 1});
  void set_k(const int64_t k);
  int64_t get_k() const;

  void set_dims(const std::vector<int64_t> &dims);
  std::vector<int64_t> get_dims();
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_OPS_ROT90_H_
