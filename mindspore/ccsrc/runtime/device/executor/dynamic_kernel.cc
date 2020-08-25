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

#include "dynamic_kernel.h"

#include "backend/session/anf_runtime_algorithm.h"
#include "common/trans.h"
#include "pipeline/jit/static_analysis/static_analysis.h"
#include "abstract/dshape.h"
#include "abstract/param_validator.h"

namespace mindspore {
namespace device {
bool DynamicKernel::Initialize() {
  MS_LOG(INFO) << "Init Start";
  is_dynamic_shape_ = AnfAlgo::IsDynamicShape(cnode_ptr_);
  if (!is_dynamic_shape_) {
    MS_LOG(INFO) << "cnode is not dynamic shape:" << cnode_ptr_->fullname_with_scope();
    return true;
  }

  is_input_dynamic_shape_ = AnfAlgo::GetBooleanAttr(cnode_ptr_, kAttrInputIsDynamicShape);
  is_output_dynamic_shape_ = AnfAlgo::GetBooleanAttr(cnode_ptr_, kAttrOutputIsDynamicShape);

  auto have_depends = AnfAlgo::HasNodeAttr(kDynamicShapeDepends, cnode_ptr_);
  if (!have_depends) {
    MS_LOG(WARNING) << "No dynamic_shape_depends found";
    return true;
  }
  MS_LOG(INFO) << "Have depends";
  auto depends_list = AnfAlgo::GetNodeAttr<std::vector<int>>(cnode_ptr_, kDynamicShapeDepends);
  // Save depend input tensor. Sync data in InferShape.
  for (auto depend : depends_list) {
    auto pre_node_with_index = AnfAlgo::GetPrevNodeOutput(cnode_ptr_, depend);
    auto output_addr = AnfAlgo::GetPrevNodeMutableOutputAddr(cnode_ptr_, depend);
    std::vector<int> shapes = trans::GetRuntimePaddingShape(pre_node_with_index.first, pre_node_with_index.second);
    auto host_type = AnfAlgo::GetOutputInferDataType(pre_node_with_index.first, pre_node_with_index.second);
    auto out_tensor = std::make_shared<tensor::Tensor>(host_type, shapes);
    out_tensor->set_device_address(output_addr);

    auto ret = depend_tensor_map_.try_emplace(depend, out_tensor);
    if (!ret.second) {
      MS_LOG(EXCEPTION) << "Insert map failed";
    }
  }
  MS_LOG(INFO) << "Init End";
  return true;
}

bool IsTupleGetItem(const AnfNodePtr &anf_node) {
  MS_EXCEPTION_IF_NULL(anf_node);
  if (!anf_node->isa<CNode>()) {
    return false;
  }
  auto cnode = anf_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto input0 = cnode->input(0);
  return IsPrimitive(input0, prim::kPrimTupleGetItem);
}

bool DynamicKernel::InferShape() {
  MS_EXCEPTION_IF_NULL(cnode_ptr_);
  MS_LOG(INFO) << "InferShape start, node:" << cnode_ptr_->fullname_with_scope();

  auto inputs = cnode_ptr_->inputs();
  if (inputs.empty()) {
    MS_LOG(EXCEPTION) << "Invalid inputs";
  }
  AbstractBasePtrList args_spec_list;
  auto primitive = GetValueNode<PrimitivePtr>(inputs[0]);

  auto input_size = AnfAlgo::GetInputTensorNum(cnode_ptr_);
  for (size_t i = 0; i < input_size; ++i) {
    auto input_with_index = AnfAlgo::GetPrevNodeOutput(cnode_ptr_, i);
    auto real_input = input_with_index.first;

    auto ret = depend_tensor_map_.find(i);
    if (ret != depend_tensor_map_.end()) {
      auto tensor_ptr = ret->second;
      // sync data from device to host
      tensor_ptr->data_sync();
      real_input->abstract()->set_value(tensor_ptr);
    }

    auto cnode_input = cnode_ptr_->input(i + 1);
    if (IsTupleGetItem(cnode_input)) {
      auto base_shape = real_input->Shape();
      if (base_shape->isa<abstract::TupleShape>()) {
        auto tuple_ptr = base_shape->cast<abstract::TupleShapePtr>();
        MS_EXCEPTION_IF_NULL(tuple_ptr);
        MS_EXCEPTION_IF_NULL(cnode_input);
        auto tuple_get_item_index = AnfAlgo::GetTupleGetItemOutIndex(cnode_input->cast<CNodePtr>());
        auto real_shape = tuple_ptr->shape().at(tuple_get_item_index);
        auto abstract_tensor = cnode_input->abstract()->cast<abstract::AbstractTensorPtr>();
        MS_EXCEPTION_IF_NULL(abstract_tensor);
        args_spec_list.emplace_back(std::make_shared<abstract::AbstractTensor>(abstract_tensor->element(), real_shape));
        continue;
      } else {
        MS_LOG(EXCEPTION) << "Node:" << cnode_ptr_->fullname_with_scope() << " input is a tuple_get_item but real input node shape is not a TupleShape";
      }
    } else if (cnode_input->isa<CNode>() && AnfAlgo::GetCNodeName(cnode_input) == "Reshape") {
      args_spec_list.emplace_back(cnode_input->abstract());
      continue;
    }
    args_spec_list.emplace_back(real_input->abstract());
  }

  auto eval_result = abstract::EvalDynamicPrim(primitive, args_spec_list);
  cnode_ptr_->set_abstract(eval_result->abstract());

  return true;
}
}  // namespace device
}  // namespace mindspore