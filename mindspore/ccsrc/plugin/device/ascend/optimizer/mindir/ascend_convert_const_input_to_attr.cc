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
#include "plugin/device/ascend/optimizer/mindir/ascend_convert_const_input_to_attr.h"

#include <algorithm>
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"

namespace mindspore::opt {
const AnfNodePtr AscendConvertConstInputToAttr::Process(const FuncGraphPtr &, const AnfNodePtr &node,
                                                        const EquivPtr &) const {
  if (node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }
  auto op_name = common::AnfAlgo::GetCNodeName(node);
  auto convert_op_info = ConvertOpInfoRegister::GetInstance().GetConvertOpInfo(op_name);
  if (convert_op_info == nullptr) {
    return nullptr;
  }

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  return ConvertToTargetOp(cnode, convert_op_info);
}

CNodePtr AscendConvertConstInputToAttr::ConvertToTargetOp(const CNodePtr &cnode, ConvertOpInfo *op_info) const {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(op_info);
  auto is_need_check = op_info->GetNeedCheckFlag();
  auto pre_check_func = op_info->GetPreCheckFunc();
  auto input_attr_info_map = op_info->GetInputAttrInfoMap();
  auto target_name = op_info->GetTargetOpName();

  // check through op custom pre-check function
  if (pre_check_func != nullptr) {
    auto ret = pre_check_func(cnode);
    if (!ret) {
      MS_LOG(DEBUG) << "Pre check function return Not Change for op " << cnode->fullname_with_scope();
      return cnode;
    }
  }

  // check input attr info
  if (!input_attr_info_map.empty()) {
    auto primitive = GetCNodePrimitive(cnode);
    MS_EXCEPTION_IF_NULL(primitive);
    auto input_names = primitive->GetAttr(kAttrInputNames);
    if (input_names == nullptr) {
      MS_LOG(DEBUG) << "input_names are nullptr in cnode[" << cnode->DebugString() << "]";
      return cnode;
    }
    auto input_names_vec = GetValue<std::vector<std::string>>(input_names);
    for (auto &iter : input_attr_info_map) {
      auto attr_name = iter.second.GetAttrName();
      auto index = iter.second.GetInputIndex();
      if (attr_name.empty()) {
        MS_LOG(ERROR) << "Attr name is emtpy for op " << target_name;
        return cnode;
      }
      if ((index < input_names_vec.size()) && (attr_name != input_names_vec[index])) {
        MS_LOG(ERROR) << "Attr name not match input name: " << attr_name << " vs " << input_names_vec[index];
      }
    }
  }

  // create target op
  auto target_op = CreateTargetOp(cnode, op_info);
  if (target_op == nullptr) {
    MS_LOG(DEBUG) << "Create target op failed for node " << cnode->fullname_with_scope();
    return cnode;
  }

  // check supported if the op need
  if (is_need_check) {
    auto ret = CheckSupported(cnode, target_op);
    if (ret == cnode) {
      MS_LOG(DEBUG) << "Check function return Not Change for op " << cnode->fullname_with_scope();
      return cnode;
    }
  }

  auto graph = cnode->func_graph();
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  if (kernel_graph != nullptr) {
    kernel_graph->FrontBackendlMapUpdate(cnode, target_op);
  }
  return target_op;
}

CNodePtr AscendConvertConstInputToAttr::CheckSupported(const CNodePtr &ori_cnode, const CNodePtr &target_cnode) const {
  MS_EXCEPTION_IF_NULL(ori_cnode);
  MS_EXCEPTION_IF_NULL(target_cnode);
  auto is_dynamic = common::AnfAlgo::IsDynamicShape(ori_cnode);
  // when cnode is a dynamic shape node, if origin op supported, use origin op
  if (is_dynamic) {
    auto ret = CheckAICoreSupported(ori_cnode);
    if (ret) {
      MS_LOG(DEBUG) << "Origin op " << ori_cnode->fullname_with_scope() << " is supported in this configuration";
      return ori_cnode;
    }
  }

  auto ret = CheckAICoreSupported(target_cnode);
  if (!ret) {
    return ori_cnode;
  }
  return target_cnode;
}

CNodePtr AscendConvertConstInputToAttr::CreateTargetOp(const CNodePtr &cnode, ConvertOpInfo *convert_op_info) const {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(convert_op_info);
  auto target_op_name = convert_op_info->GetTargetOpName();
  auto input_attr_info_map = convert_op_info->GetInputAttrInfoMap();

  auto primitive = GetCNodePrimitive(cnode);
  MS_EXCEPTION_IF_NULL(primitive);
  auto target_primitive = std::make_shared<Primitive>(target_op_name);
  MS_EXCEPTION_IF_NULL(target_primitive);
  std::vector<AnfNodePtr> new_inputs;
  auto inputs = cnode->inputs();
  new_inputs.push_back(inputs[0]);
  for (size_t i = 0; i < inputs.size() - 1; ++i) {
    auto input_node = inputs[i + 1];
    MS_EXCEPTION_IF_NULL(input_node);
    if (IsPrimitiveCNode(input_node, prim::kPrimDepend)) {
      input_node = AnfUtils::VisitKernel(input_node, 0).first;
    }

    auto iter = input_attr_info_map.find(i);
    if (iter != input_attr_info_map.end() && input_node->isa<ValueNode>() && !HasAbstractMonad(input_node)) {
      auto value_node = input_node->cast<ValueNodePtr>();
      MS_EXCEPTION_IF_NULL(value_node);
      MS_LOG(DEBUG) << "start erase input[" << i << "] of cnode[" + cnode->DebugString() + "]";
      auto value = value_node->value();
      if (value->isa<tensor::Tensor>()) {
        auto tensor = value->cast<tensor::TensorPtr>();
        if (tensor->data().const_data() == nullptr) {
          MS_LOG(DEBUG) << "Const input data ptr is null from op " << cnode->fullname_with_scope() << "'s input " << i;
          return nullptr;
        }
      }

      auto attr_name = iter->second.GetAttrName();
      target_primitive->set_attr(attr_name, value);
    } else {
      new_inputs.push_back(inputs[i + 1]);
    }
  }

  // Update cnode's inputs
  new_inputs[0] = NewValueNode(target_primitive);
  auto graph = cnode->func_graph();
  MS_EXCEPTION_IF_NULL(graph);
  auto new_cnode = opt::NewCNode(new_inputs, graph, {cnode});
  MS_EXCEPTION_IF_NULL(new_cnode);
  new_cnode->set_abstract(cnode->abstract());
  new_cnode->set_scope(cnode->scope());
  new_cnode->set_primal_attrs(cnode->primal_attrs());
  new_cnode->set_attrs(cnode->attrs());
  MS_LOG(INFO) << "Create op " << new_cnode->fullname_with_scope() << " from " << cnode->fullname_with_scope();
  return new_cnode;
}
}  // namespace mindspore::opt
