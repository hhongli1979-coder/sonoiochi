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
#include "plugin/device/ascend/optimizer/mindir/reg_ascend_const_input_to_attr.h"

namespace mindspore::opt {
const AnfNodePtr AscendConvertConstInputToAttr::Process(const FuncGraphPtr &, const AnfNodePtr &node,
                                                        const EquivPtr &) const {
  if (node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }
  auto op_name = common::AnfAlgo::GetCNodeName(node);
  auto is_dynamic = common::AnfAlgo::IsDynamicShape(node);
  auto convert_op_info = ConvertOpInfoRegister::GetInstance().GetConvertOpInfo(op_name, kAscendDevice, is_dynamic);
  if (convert_op_info == nullptr) {
    return nullptr;
  }

  auto origin_op = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(origin_op);
  return ConvertToTargetOp(origin_op, convert_op_info);
}

CNodePtr AscendConvertConstInputToAttr::ConvertToTargetOp(const CNodePtr &origin_op, ConvertOpInfo *op_info) const {
  MS_EXCEPTION_IF_NULL(origin_op);
  MS_EXCEPTION_IF_NULL(op_info);
  auto is_need_check = op_info->GetNeedCheckFlag();
  auto pre_check_func = op_info->GetPreCheckFunc();
  auto input_attr_info_map = op_info->GetInputAttrInfoMap();
  auto target_name = op_info->GetTargetOpName();

  // check through op custom pre-check function
  if (pre_check_func != nullptr) {
    auto ret = pre_check_func(origin_op);
    if (!ret) {
      MS_LOG(DEBUG) << "Pre check function return Not Change for op " << origin_op->fullname_with_scope();
      return origin_op;
    }
  }

  // check input attr info
  if (!input_attr_info_map.empty()) {
    auto primitive = GetCNodePrimitive(origin_op);
    MS_EXCEPTION_IF_NULL(primitive);
    auto input_names = primitive->GetAttr(kAttrInputNames);
    if (input_names == nullptr) {
      MS_LOG(DEBUG) << "input_names are nullptr in cnode[" << origin_op->DebugString() << "]";
      return origin_op;
    }
    auto input_names_vec = GetValue<std::vector<std::string>>(input_names);
    for (auto &iter : input_attr_info_map) {
      auto attr_name = iter.second.GetAttrName();
      auto index = iter.second.GetInputIndex();
      if (attr_name.empty()) {
        MS_LOG(ERROR) << "Attr name is emtpy for op " << target_name;
        return origin_op;
      }
      if ((index < input_names_vec.size()) && (attr_name != input_names_vec[index])) {
        MS_LOG(ERROR) << "Attr name not match input name: " << attr_name << " vs " << input_names_vec[index];
      }
    }
  }

  // check supported if the op need
  auto graph = origin_op->func_graph();
  auto kernel_graph = graph->cast<KernelGraphPtr>();
  if (is_need_check) {
    auto is_dynamic = common::AnfAlgo::IsDynamicShape(origin_op);
    // when cnode is a dynamic shape node, if origin op supported, use origin op
    if (is_dynamic) {
      auto ret = CheckAICoreSupported(origin_op);
      if (ret) {
        MS_LOG(DEBUG) << "Origin op " << origin_op->fullname_with_scope() << " is supported in this configuration";
        return origin_op;
      }
    }

    auto target_op = CreateTargetOp(origin_op, op_info);
    if (target_op == nullptr) {
      MS_LOG(DEBUG) << "Create target op failed for node " << origin_op->fullname_with_scope();
      return origin_op;
    }

    auto ret = CheckAICoreSupported(target_op);
    if (!ret) {
      return origin_op;
    }

    if (kernel_graph != nullptr) {
      kernel_graph->FrontBackendlMapUpdate(origin_op, target_op);
    }
    return target_op;
  } else {
    auto target_op = CreateTargetOp(origin_op, op_info);
    if (target_op == nullptr) {
      MS_LOG(DEBUG) << "Create target op failed for node " << origin_op->fullname_with_scope();
      return origin_op;
    }
    if (kernel_graph != nullptr) {
      kernel_graph->FrontBackendlMapUpdate(origin_op, target_op);
    }
    return target_op;
  }
}

CNodePtr AscendConvertConstInputToAttr::CreateTargetOp(const CNodePtr &origin_op,
                                                       ConvertOpInfo *convert_op_info) const {
  MS_EXCEPTION_IF_NULL(origin_op);
  MS_EXCEPTION_IF_NULL(convert_op_info);
  auto target_op_name = convert_op_info->GetTargetOpName();
  auto input_attr_info_map = convert_op_info->GetInputAttrInfoMap();

  auto origin_primitive = GetCNodePrimitive(origin_op);
  MS_EXCEPTION_IF_NULL(origin_primitive);
  auto target_primitive = std::make_shared<Primitive>(target_op_name);
  MS_EXCEPTION_IF_NULL(target_primitive);
  target_primitive->SetAttrs(origin_primitive->attrs());
  std::vector<AnfNodePtr> target_inputs;
  auto inputs = origin_op->inputs();
  target_inputs.push_back(inputs[0]);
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
      MS_LOG(DEBUG) << "start erase input[" << i << "] of cnode[" + origin_op->DebugString() + "]";
      auto value = value_node->value();
      if (value->isa<tensor::Tensor>()) {
        auto tensor = value->cast<tensor::TensorPtr>();
        if (tensor->data().const_data() == nullptr) {
          MS_LOG(DEBUG) << "Const input data ptr is null from op " << origin_op->fullname_with_scope() << "'s input "
                        << i;
          return nullptr;
        }
      }

      auto attr_name = iter->second.GetAttrName();
      target_primitive->set_attr(attr_name, value);
    } else {
      target_inputs.push_back(inputs[i + 1]);
    }
  }

  // Update target_op's inputs
  target_inputs[0] = NewValueNode(target_primitive);
  auto graph = origin_op->func_graph();
  MS_EXCEPTION_IF_NULL(graph);
  auto target_op = opt::NewCNode(target_inputs, graph, {origin_op});
  MS_EXCEPTION_IF_NULL(target_op);
  target_op->set_abstract(origin_op->abstract());
  target_op->set_scope(origin_op->scope());
  target_op->set_primal_attrs(origin_op->primal_attrs());
  target_op->set_attrs(origin_op->attrs());
  MS_LOG(INFO) << "Create op " << target_op->fullname_with_scope() << " debug string:" << target_op->DebugString()
               << " from " << origin_op->fullname_with_scope() << " debug string:" << target_op->DebugString();
  return target_op;
}
}  // namespace mindspore::opt
