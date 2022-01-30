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
#include "backend/optimizer/pass/convert_const_input_to_attr.h"
#include "abstract/const_input_to_attr_registry.h"
#include "backend/optimizer/common/helper.h"
#include "utils/utils.h"
#include "utils/ms_context.h"
#include "base/core_ops.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "backend/kernel_compiler/common_utils.h"

namespace mindspore {
namespace opt {
const AnfNodePtr ConvertConstInputToAttr::Process(const FuncGraphPtr &, const AnfNodePtr &node,
                                                  const EquivPtr &) const {
  if (node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto node_name = AnfUtils::GetCNodeName(cnode);
  abstract::ConstInputToAttrInfoRegister reg;
  if (!abstract::ConstInputToAttrInfoRegistry::Instance().GetRegisterByOpName(node_name, &reg)) {
    return nullptr;
  }
  if (node_name == prim::kPrimEmbeddingLookup->name() || node_name == prim::kPrimEmbeddingLookupCommGrad->name()) {
    if (!AnfAlgo::HasNodeAttr(kAttrPrimitiveTarget, cnode)) {
      return nullptr;
    }
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  if (node_name == prim::kPrimGatherD->name()) {
    if (device != kGPUDevice) {
      return nullptr;
    }
  }
  if (AnfAlgo::IsDynamicShape(cnode)) {
    if (!IsSpecialDynamicOp(device, node_name)) {
      MS_LOG(DEBUG) << "Node " << cnode->fullname_with_scope() << " is dynamic shape, so no need to convert";
      return nullptr;
    }
  }
  ConstInputToAttr(cnode, reg.GetConstInputAttrInfo());

  return node;
}
}  // namespace opt
}  // namespace mindspore
