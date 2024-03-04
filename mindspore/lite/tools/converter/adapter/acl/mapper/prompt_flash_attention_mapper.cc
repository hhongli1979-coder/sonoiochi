/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/converter/adapter/acl/mapper/prompt_flash_attention_mapper.h"
#include <memory>
#include <string>
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "src/common/log_util.h"
#include "ops/auto_generate/gen_lite_ops.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
STATUS PromptFlashAttentionMapper::Mapper(const CNodePtr &cnode) {
  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get value node and primitive from cnode failed.";
    return lite::RET_ERROR;
  }
  auto layout_val = src_prim->GetAttr(ops::kInputLayout);
  if (layout_val == nullptr) {
    MS_LOG(ERROR) << "Get input_layout attr from cnode failed.";
    return lite::RET_ERROR;
  }

  if (layout_val->isa<Int64Imm>()) {
    return lite::RET_OK;
  }
  auto layout_str = GetValue<std::string>(layout_val);
  int64_t layout = 0;
  if (layout_str == "BSH") {
    layout = 0;
  } else if (layout_str == "BNSD") {
    layout = 1;
  } else {
    MS_LOG(ERROR) << "Get input_layout attr must be BSH or BNSD, but got " << layout_str;
    return lite::RET_ERROR;
  }
  src_prim->AddAttr(ops::kInputLayout, MakeValue(layout));
  value_node->set_value(src_prim);
  return lite::RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNamePromptFlashAttention, PromptFlashAttentionMapper)
}  // namespace lite
}  // namespace mindspore
