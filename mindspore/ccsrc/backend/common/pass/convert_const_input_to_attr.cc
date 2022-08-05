/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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
#include "backend/common/pass/convert_const_input_to_attr.h"

#include <algorithm>
#include "backend/common/optimizer/const_input_to_attr.h"
#include "backend/common/optimizer/const_input_to_attr_factory.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore::opt {
CNodePtr CreateTargetOp(const CNodePtr &cnode, RegisterHelper *reg_info) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(reg_info);
  auto target_op_name = reg_info->GetTargetOpName();
  auto input_attr_info_map = reg_info->GetInputAttrInfoMap();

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
          return nullptr;
        }
      }

      auto attr_name = iter->second.attr_name_;
      if (attr_name.empty()) {
        auto input_names = primitive->GetAttr(kAttrInputNames);
        if (input_names == nullptr) {
          MS_LOG(DEBUG) << "input_names are nullptr in cnode[" << cnode->DebugString() << "]";
          return nullptr;
        }
        auto input_names_vec = GetValue<std::vector<std::string>>(input_names);
        attr_name = input_names_vec[i];
        MS_LOG(DEBUG) << "Attr name is not set, using input name " << input_names_vec[i] << " instead for input " << i;
      }
      target_primitive->set_attr(attr_name, value);
    } else {
      new_inputs.push_back(inputs[i + 1]);
    }
  }

  // Update cnode's inputs
  new_inputs[0] = NewValueNode(target_primitive);
  auto graph = cnode->func_graph();
  MS_EXCEPTION_IF_NULL(graph);
  auto new_cnode = NewCNode(new_inputs, graph, {cnode});
  MS_EXCEPTION_IF_NULL(new_cnode);
  new_cnode->set_abstract(cnode->abstract());
  new_cnode->set_scope(cnode->scope());
  new_cnode->set_primal_attrs(cnode->primal_attrs());
  new_cnode->set_attrs(cnode->attrs());
  MS_LOG(INFO) << "Create op " << new_cnode->fullname_with_scope() << " from " << cnode->fullname_with_scope();
  return new_cnode;
}

CNodePtr ConvertToTargetOp(const CNodePtr &cnode, RegisterHelper *reg_info) {
  MS_EXCEPTION_IF_NULL(cnode);
  MS_EXCEPTION_IF_NULL(reg_info);
  auto is_need_check = reg_info->GetNeedCheckFlag();
  auto pre_check_func = reg_info->GetPreCheckFunc();
  auto input_attr_info_map = reg_info->GetInputAttrInfoMap();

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
      auto attr_name = iter.second.attr_name_;
      auto index = iter.second.input_index_;
      if ((!attr_name.empty()) && (index < input_names_vec.size()) && (attr_name != input_names_vec[index])) {
        MS_LOG(ERROR) << "Attr name not match input name: " << attr_name << " vs " << input_names_vec[index];
      }
    }
  }

  // create target op
  auto target_op = CreateTargetOp(cnode, reg_info);
  if (target_op == nullptr) {
    MS_LOG(DEBUG) << "Create target op failed for node " << cnode->fullname_with_scope();
    return cnode;
  }

  // check supported if you need
  if (is_need_check) {
    auto check_func = reg_info->GetCheckFunc();
    if (check_func != nullptr) {
      auto ret = check_func(cnode, target_op);
      if (ret == cnode) {
        MS_LOG(DEBUG) << "Check function return Not Change for op " << cnode->fullname_with_scope();
        return cnode;
      }
    } else {
      MS_LOG(WARNING) << "Check function not register for op " << cnode->fullname_with_scope();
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

const AnfNodePtr ConvertConstInputToAttr::Process(const FuncGraphPtr &, const AnfNodePtr &node,
                                                  const EquivPtr &) const {
  if (node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }
  auto op_name = common::AnfAlgo::GetCNodeName(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  std::string primitive_target;
  if (common::AnfAlgo::HasNodeAttr(kAttrPrimitiveTarget, cnode)) {
    primitive_target = common::AnfAlgo::GetNodeAttr<std::string>(cnode, kAttrPrimitiveTarget);
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  if (device_name != primitive_target && !primitive_target.empty()) {
    MS_LOG(WARNING) << "primitive target does not match device name: " << device_name
                    << ", primitive_target: " << primitive_target;
    device_name = primitive_target;
  }
  auto is_dynamic_shape = common::AnfAlgo::IsDynamicShape(node);

  auto reg_info = ConstInputToAttrRegister::GetInstance().GetConstToAttrInfo(op_name, device_name, is_dynamic_shape);
  if (!reg_info) {
    return nullptr;
  }

  auto old_selector = common::GetEnv(kTbeOldSelector);
  if (old_selector == "1") {
    mindspore::HashSet<size_t> attr_index;
    for (auto &iter : reg_info->GetInputAttrInfoMap()) {
      attr_index.insert(iter.second.input_index_);
    }
    return ConstInputToAttr(cnode, attr_index);
  } else {
    return ConvertToTargetOp(cnode, reg_info);
  }
}
}  // namespace mindspore::opt
