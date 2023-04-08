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
#include "plugin/device/ascend/optimizer/mindir/enable_convert_input_to_attr.h"
#include <algorithm>
#include "backend/common/pass/const_input_to_attr.h"
#include "include/backend/optimizer/op_adaptation_info_factory.h"
#include "include/common/utils/anfalgo.h"
namespace mindspore::opt {
const AnfNodePtr EnableConvertInputToAttr::Process(const FuncGraphPtr &, const AnfNodePtr &node,
                                                   const EquivPtr &) const {
  if (node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto name = common::AnfAlgo::GetCNodeName(node);
  ConstInputToAttrInfoRegister reg;
  if (!ConstInputToAttrInfoRegistry::Instance().GetRegisterByOpName(name, &reg)) {
    return nullptr;
  }
  auto ret = ConstInputToAttr(cnode, reg.GetConstInputAttrInfo());
  return ret;
}
}  // namespace mindspore::opt
