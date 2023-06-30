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

#include "tools/converter/adapter/acl/mapper/cumsum_mapper.h"
#include <memory>
#include <vector>
#include "tools/converter/adapter/acl/common/utils.h"
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "src/common/log_util.h"
#include "ops/cumsum.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace lite {
namespace {
constexpr size_t kNameInputNum = 2;
}  // namespace

STATUS CumSumMapper::Mapper(const CNodePtr &cnode) {
  ValueNodePtr value_node = nullptr;
  PrimitivePtr src_prim = nullptr;
  if (GetValueNodeAndPrimFromCnode(cnode, &value_node, &src_prim) != lite::RET_OK) {
    MS_LOG(ERROR) << "Get value node and primitive from cnode failed.";
    return lite::RET_ERROR;
  }
  auto dst_prim = std::make_shared<acl::Cumsum>();
  if (MoveAttrMap(cnode, dst_prim) != RET_OK) {
    MS_LOG(ERROR) << "CumSumMapper mapper failed.";
    return RET_ERROR;
  }
  auto exclusive_attr = src_prim->GetAttr(ops::kExclusive);
  if (exclusive_attr != nullptr) {
    dst_prim->AddAttr(ops::kExclusive, exclusive_attr);
  } else {
    dst_prim->AddAttr(ops::kExclusive, MakeValue<bool>(false));
  }

  auto reverse_attr = src_prim->GetAttr(ops::kReverse);
  if (reverse_attr != nullptr) {
    dst_prim->AddAttr(ops::kReverse, reverse_attr);
  } else {
    dst_prim->AddAttr(ops::kReverse, MakeValue<bool>(false));
  }
  auto func_graph = cnode->func_graph();

  int status = AddIntAttrToInput(func_graph, cnode, src_prim, ops::kAxis, false);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Add axis constant value to input failed.";
    return RET_ERROR;
  }
  value_node->set_value(dst_prim);
  return lite::RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameCumSum, CumSumMapper)
}  // namespace lite
}  // namespace mindspore
