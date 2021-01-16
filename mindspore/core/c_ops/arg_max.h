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

#ifndef MINDSPORE_CORE_C_OPS_ARG_MAX_H_
#define MINDSPORE_CORE_C_OPS_ARG_MAX_H_
#include <string>
#include <vector>
#include <memory>

#include "c_ops/primitive_c.h"
#include "c_ops/op_utils.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace cops {
constexpr auto kNameArgMax = "Argmax";
class ArgMax : public PrimitiveC {
 public:
  ArgMax() : PrimitiveC(kNameArgMax) { InitIOName({"x"}, {"output"}); }
  explicit ArgMax(const std::string k_name) : PrimitiveC(k_name) { InitIOName({"x"}, {"output"}); }
  ~ArgMax() = default;
  MS_DECLARE_PARENT(ArgMax, PrimitiveC);
  void Init(const bool keep_dims, const int64_t axis = -1);
  void set_axis(const int64_t axis);
  void set_keep_dims(const bool keep_dims);

  int64_t get_axis() const;
  bool get_keep_dims() const;
};
AbstractBasePtr ArgMaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args);
using PrimArgMaxPtr = std::shared_ptr<ArgMax>;
}  // namespace cops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_C_OPS_ARG_MAX_H_
