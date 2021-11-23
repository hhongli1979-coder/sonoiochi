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

#ifndef MINDSPORE_CORE_OPS_ADD_V2_H_
#define MINDSPORE_CORE_OPS_ADD_V2_H_

#include <memory>
#include <string>
#include <vector>

#include "ops/base_operator.h"
#include "ops/primitive_c.h"
#include "abstract/abstract_value.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
constexpr auto kNameAddV2 = "AddV2";
class MIND_API AddV2 : public BaseOperator {
 public:
  MIND_API_BASE_MEMBER(AddV2);
  explicit AddV2(const std::string &k_name = kNameAddV2) : BaseOperator(k_name) { InitIOName({"x", "y"}, {"output"}); }
  void Init();
};

AbstractBasePtr AddV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args);
using kPrimAddV2Ptr = std::shared_ptr<AddV2>;
}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_ADD_V2_H_
