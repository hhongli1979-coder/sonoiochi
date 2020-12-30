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

#ifndef MINDSPORE_CORE_C_OPS_REDUCESUM_H_
#define MINDSPORE_CORE_C_OPS_REDUCESUM_H_
#include <map>
#include <vector>
#include <string>
#include <memory>
#include "c_ops/reduce.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
constexpr auto kNameReduceSum = "ReduceSum";
class ReduceSum : public Reduce {
 public:
  ReduceSum() : Reduce(kNameReduceSum) { InitIOName({"input_x", "axis"}, {"y"}); }
  ~ReduceSum() = default;
  MS_DECLARE_PARENT(ReduceSum, Reduce);
  void Init(const bool keep_dims);
  void set_keep_dims(const bool keep_dims);
  bool get_keep_dims() const;
};
}  // namespace mindspore

#endif  // MINDSPORE_CORE_C_OPS_REDUCESUM_H_
