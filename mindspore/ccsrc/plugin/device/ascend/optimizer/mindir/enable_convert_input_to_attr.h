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

#ifndef MINDSPORE_ENABLE_CONVERT_INPUT_TO_ATTR_H
#define MINDSPORE_ENABLE_CONVERT_INPUT_TO_ATTR_H
#include <string>
#include "utils/hash_map.h"
#include "utils/hash_set.h"
#include "ir/anf.h"
#include "include/backend/optimizer/optimizer.h"
namespace mindspore {
namespace opt {
class EnableConvertInputToAttr : public PatternProcessPass {
 public:
  explicit EnableConvertInputToAttr(bool multigraph = true)
    : PatternProcessPass("enable_convert_input_to_attr", multigraph) {}
  ~EnableConvertInputToAttr() override = default;

  const AnfNodePtr Process(const FuncGraphPtr &, const AnfNodePtr &node, const EquivPtr &) const override;
};
}  // namespace opt
}  // namespace mindspore



#endif  // MINDSPORE_ENABLE_CONVERT_INPUT_TO_ATTR_H
