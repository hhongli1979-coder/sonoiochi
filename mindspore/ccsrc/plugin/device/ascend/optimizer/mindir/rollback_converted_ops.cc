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
#include "plugin/device/ascend/optimizer/mindir/rollback_converted_ops.h"

#include <algorithm>
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "plugin/device/ascend/optimizer/mindir/reg_ascend_const_input_to_attr.h"

namespace mindspore::opt {
const AnfNodePtr RollbackConvertedOps::Process(const FuncGraphPtr &, const AnfNodePtr &node, const EquivPtr &) const {
  if (node == nullptr || !AnfUtils::IsRealCNodeKernel(node)) {
    return nullptr;
  }
  auto op_name = common::AnfAlgo::GetCNodeName(node);
  auto convert_op_info = ConvertOpInfoRegister::GetInstance().GetConvertOpInfoByTargetOp(op_name, kAscendDevice, false);
  if (convert_op_info == nullptr) {
    return nullptr;
  }

  auto target_op = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(target_op);
  return ConvertToOriginOp(target_op, convert_op_info);
}

CNodePtr RollbackConvertedOps::ConvertToOriginOp(const CNodePtr &target_op, ConvertOpInfo *op_info) const {
  MS_EXCEPTION_IF_NULL(target_op);
  MS_EXCEPTION_IF_NULL(op_info);
  auto is_need_check = op_info->GetNeedCheckFlag();
  auto pre_check_func = op_info->GetPreCheckFunc();
  auto graph = target_op->func_graph();
  auto kernel_graph = graph->cast<KernelGraphPtr>();

  // create origin op
  auto origin_op = CreateOriginOp(target_op, op_info);

  // to verify whether the origin op can convert to target, once not, return origin_op
  // check through op custom pre-check function
  if (pre_check_func != nullptr) {
    auto ret = pre_check_func(origin_op);
    if (!ret) {
      MS_LOG(DEBUG) << "Pre check function return fail for op " << origin_op->fullname_with_scope()
                    << ", rollback from target op " << target_op->fullname_with_scope();
      if (kernel_graph != nullptr) {
        kernel_graph->FrontBackendlMapUpdate(target_op, origin_op);
      }
      return origin_op;
    }
  }

  // check supported if the op need
  if (is_need_check) {
    auto ret = SelectSupported(target_op, target_op);
    if (ret == origin_op) {
      MS_LOG(DEBUG) << "Select function return origin op " << origin_op->fullname_with_scope();
      if (kernel_graph != nullptr) {
        kernel_graph->FrontBackendlMapUpdate(target_op, origin_op);
      }
      return origin_op;
    }
  }

  return target_op;
}

CNodePtr RollbackConvertedOps::SelectSupported(const CNodePtr &ori_cnode, const CNodePtr &target_cnode) const {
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

CNodePtr RollbackConvertedOps::CreateOriginOp(const CNodePtr &target_op, ConvertOpInfo *convert_op_info) const {
  MS_EXCEPTION_IF_NULL(target_op);
  MS_EXCEPTION_IF_NULL(convert_op_info);
  auto origin_op_name = convert_op_info->GetOriginOpName();
  auto input_attr_info_map = convert_op_info->GetInputAttrInfoMap();

  auto target_primitive = GetCNodePrimitive(target_op);
  MS_EXCEPTION_IF_NULL(target_primitive);
  auto origin_primitive = std::make_shared<Primitive>(origin_op_name);
  MS_EXCEPTION_IF_NULL(origin_primitive);
  origin_primitive->SetAttrs(target_primitive->attrs());
  std::vector<AnfNodePtr> origin_inputs;
  auto target_inputs = target_op->inputs();
  origin_inputs.push_back(NewValueNode(origin_primitive));
  for (size_t i = 0; i < target_inputs.size() - 1; ++i) {
    origin_inputs.push_back(target_inputs[i + 1]);
  }

  for (auto iter : input_attr_info_map) {
    auto input_index = iter.second.GetInputIndex() + 1;
    auto attr_name = iter.second.GetAttrName();
    auto attr_value = origin_primitive->GetAttr(attr_name);
    if (attr_value == nullptr) {
      MS_LOG(ERROR) << "Get Attr value failed for input index " << input_index << " attr name " << attr_name;
      return nullptr;
    }
    auto input_node = std::make_shared<ValueNode>(attr_value);
    origin_inputs.insert(origin_inputs.begin() + input_index, input_node);
    origin_primitive->EraseAttr(attr_name);
  }

  auto graph = target_op->func_graph();
  MS_EXCEPTION_IF_NULL(graph);
  auto origin_cnode = opt::NewCNode(origin_inputs, graph, {target_op});
  MS_EXCEPTION_IF_NULL(origin_cnode);
  origin_cnode->set_abstract(target_op->abstract());
  origin_cnode->set_scope(target_op->scope());
  origin_cnode->set_primal_attrs(target_op->primal_attrs());
  MS_LOG(INFO) << "Create origin op " << origin_cnode->fullname_with_scope() << " from target op "
               << target_op->fullname_with_scope();
  return origin_cnode;
}
}  // namespace mindspore::opt
