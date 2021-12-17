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

#include "backend/optimizer/ascend/dynamic_shape/ascend_dynamic_shape_helper.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "utils/utils.h"
namespace mindspore {
namespace {
constexpr auto kInfer = "DS_Infer";
constexpr auto kInit = "DS_Init";
constexpr auto kUpdate = "DS_Update";
constexpr char kBaseNodeNameAttrName[] = "base_node_name";
constexpr char kFakeInferFlagAttrName[] = "fake_infer";
constexpr char kJustSync[] = "just_sync";

bool IsRealCNode(const BaseRef &n) {
  if (utils::isa<CNodePtr>(n)) {
    CNodePtr cnode = utils::cast<CNodePtr>(n);
    return AnfUtils::IsRealKernel(cnode);
  }
  return false;
}
}  // namespace
namespace opt::dynamic_shape {
bool IsGeneralOp(const BaseRef &n) {
  if (IsDynamicOp(n)) {
    return false;
  }

  if (IsInheritedDynamicOp(n)) {
    return false;
  }

  return IsRealCNode(n);
}

bool IsDynamicOp(const BaseRef &n) {
  if (!IsRealCNode(n)) {
    return false;
  }

  CNodePtr cnode = utils::cast<CNodePtr>(n);
  MS_EXCEPTION_IF_NULL(cnode);
  auto op_name = AnfAlgo::GetCNodeName(cnode);
  return kComputeDepend.find(op_name) != kComputeDepend.end();
}

bool IsInheritedDynamicOp(const BaseRef &n) {
  if (IsDynamicOp(n)) {
    return false;
  }

  if (!IsRealCNode(n)) {
    return false;
  }

  CNodePtr cnode = utils::cast<CNodePtr>(n);
  MS_EXCEPTION_IF_NULL(cnode);
  return AnfAlgo::IsNodeInputDynamicShape(cnode) || AnfUtils::IsNodeOutputDynamicShape(cnode);
}

CustomCNodePtr GenInferNode(const AnfNodePtr &node, bool fake_flag) {
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto kernel_mod = AnfAlgo::GetKernelMod(cnode);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  CustomCNodePtr infer_cnode = nullptr;
  if (fake_flag) {
    infer_cnode =
      std::make_shared<CustomCNode>(std::vector<AnfNodePtr>{NewValueNode(std::make_shared<Primitive>(kInfer))},
                                    cnode->func_graph(), [](OpContext<DeviceTensor> *const, void *) { return; });
    AnfAlgo::SetNodeAttr(kFakeInferFlagAttrName, MakeValue<bool>(true), infer_cnode);
  } else {
    infer_cnode = std::make_shared<CustomCNode>(
      std::vector<AnfNodePtr>{NewValueNode(std::make_shared<Primitive>(kInfer))}, cnode->func_graph(),
      [kernel_mod](OpContext<DeviceTensor> *const, void *) { kernel_mod->InferOp(); });
  }
  infer_cnode->set_kernel_info(std::make_shared<device::KernelInfo>());
  AnfAlgo::SetNodeAttr(kBaseNodeNameAttrName, MakeValue<std::string>(node->fullname_with_scope()), infer_cnode);
  return infer_cnode;
}

CustomCNodePtr GenInitNode(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto kernel_mod = AnfAlgo::GetKernelMod(cnode);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  auto init_cnode = std::make_shared<CustomCNode>(
    std::vector<AnfNodePtr>{NewValueNode(std::make_shared<Primitive>(kInit))}, cnode->func_graph(),
    [kernel_mod](OpContext<DeviceTensor> *const, void *) { kernel_mod->InitOp(); });
  init_cnode->set_kernel_info(std::make_shared<device::KernelInfo>());
  AnfAlgo::SetNodeAttr(kBaseNodeNameAttrName, MakeValue<std::string>(node->fullname_with_scope()), init_cnode);
  return init_cnode;
}

CustomCNodePtr GenUpdateNode(const AnfNodePtr &node, bool just_sync_flag) {
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto kernel_mod = AnfAlgo::GetKernelMod(cnode);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  auto update_cnode = std::make_shared<CustomCNode>(
    std::vector<AnfNodePtr>{NewValueNode(std::make_shared<Primitive>(kUpdate))}, cnode->func_graph(),
    [kernel_mod](OpContext<DeviceTensor> *const, void *) { kernel_mod->UpdateOp(); });
  update_cnode->set_kernel_info(std::make_shared<device::KernelInfo>());
  AnfAlgo::SetNodeAttr(kBaseNodeNameAttrName, MakeValue<std::string>(node->fullname_with_scope()), update_cnode);

  if (just_sync_flag) {
    AnfAlgo::SetNodeAttr(kJustSync, MakeValue<bool>(true), update_cnode);
  }
  return update_cnode;
}

bool IsDynUpdate(const CustomCNodePtr &ccnode) { return !AnfAlgo::HasNodeAttr(kJustSync, ccnode); }

CustomCNodeManager &CustomCNodeManager::Instance() {
  static CustomCNodeManager instance{};
  return instance;
}
}  // namespace opt::dynamic_shape
}  // namespace mindspore
