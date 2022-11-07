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

#include "tools/converter/adapter/acl/mapper/eltwise_mapper.h"
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "ops/op_utils.h"
#include "src/common/log_util.h"

namespace mindspore {
namespace lite {
namespace {
constexpr auto kNumFlagTwo = 2;
}
STATUS EltWiseMapper::Mapper(const CNodePtr &cnode) {
  if (AddAttrForDynInputPrimitive(cnode, ops::kN) != RET_OK) {
    MS_LOG(ERROR) << "EltWise mapper failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS ClipMapper::Mapper(const CNodePtr &cnode) {
  size_t clip_input_number_1 = 2;
  if (cnode->size() != clip_input_number_1) {
    return lite::RET_OK;
  }
  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get primitive from cnode failed.";
    return lite::RET_ERROR;
  }
  auto func_graph = cnode->func_graph();
  CHECK_NULL_RETURN(func_graph);
  auto status = AddAttrToInput(func_graph, cnode, src_prim, ops::kMin, kNumFlagTwo);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "Add constant attr " << ops::kMin << " to input failed.";
    return lite::RET_ERROR;
  }
  status = AddAttrToInput(func_graph, cnode, src_prim, ops::kMax, kNumFlagTwo);
  if (status != lite::RET_OK) {
    MS_LOG(ERROR) << "Add constant attr " << ops::kMax << " to input failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameEltwise, EltWiseMapper)
REGISTER_PRIMITIVE_MAPPER(kNameClip, ClipMapper)
}  // namespace lite
}  // namespace mindspore
