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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_ADAPTER_ACL_MAPPER_UNSQUEEZE_MAPPER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_ADAPTER_ACL_MAPPER_UNSQUEEZE_MAPPER_H_

#include <vector>
#include "tools/converter/adapter/acl/mapper/primitive_mapper.h"
#include "ops/unsqueeze.h"

namespace mindspore {
namespace lite {
using mindspore::ops::kNameUnsqueeze;

class UnsqueezeMapper : public PrimitiveMapper {
 public:
  UnsqueezeMapper() : PrimitiveMapper(kNameUnsqueeze) {}

  ~UnsqueezeMapper() override = default;

  STATUS Mapper(const CNodePtr &cnode) override;

 private:
  bool GetAxesValue(AnfNodePtr input_node, std::vector<int64_t> *axes_val);
};
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_ADAPTER_ACL_MAPPER_UNSQUEEZE_MAPPER_H_
