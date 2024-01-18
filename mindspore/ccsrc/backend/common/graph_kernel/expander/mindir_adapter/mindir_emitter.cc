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
#include "backend/common/graph_kernel/expander/mindir_adapter/mindir_emitter.h"
#include <algorithm>
#include "ir/primitive.h"
#include "backend/common/graph_kernel/expander/mindir_adapter/anf_node_holder.h"
#include "backend/common/graph_kernel/model/op_register.h"
#include "include/backend/anf_runtime_algorithm.h"

namespace mindspore::graphkernel::expander {
NodePtr MindirEmitter::EmitOp(MetaOp op, const NodePtrList &args, const NodePtrDict &kargs) {
  auto func = emit_functions[static_cast<int>(op)];
  if (func == nullptr) {
    MS_LOG(INTERNAL_EXCEPTION) << "The emit function of op " << MetaOpStr[static_cast<int>(op)] << "("
                               << static_cast<int>(op) << ") is nullptr.";
  }
  return func(this, MetaOpStr[static_cast<int>(op)], args, kargs);
}

NodePtrList MindirEmitter::Inputs(const CNodePtr &cnode) {
  NodePtrList result(cnode->size() - 1);
  auto &inputs = cnode->inputs();
  for (size_t i = 1; i < inputs.size(); ++i) {
    auto node = inputs[i];
    // Tensor has no device type in build_info, so skip
    if (node->isa<ValueNode>()) {
      result[i - 1] = NewNode(node);
      continue;
    }
    auto p = func_graph_->add_parameter();
    p->set_abstract(node->abstract());
    if (node->isa<Parameter>()) {
      // Parameter has no output type in build info, so create one from input of cnode
      auto kernel_info = std::make_shared<device::KernelInfo>();
      p->set_kernel_info(kernel_info);
      auto build_info = AnfAlgo::GetSelectKernelBuildInfo(node);
      MS_EXCEPTION_IF_NULL(build_info);
      auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>(build_info);
      MS_EXCEPTION_IF_NULL(builder);
      builder->SetOutputsDeviceType({AnfAlgo::GetInputDeviceDataType(cnode, i - 1)});
      kernel_info->set_select_kernel_build_info(builder->Build());
    } else {
      p->set_kernel_info(node->kernel_info_ptr());
    }
    result[i - 1] = NewNode(p);
  }
  infer_->HandleInputs(result);
  return result;
}

NodePtr MindirEmitter::DefaultEmitFunc(const std::string &op_name, const NodePtrList &args, const NodePtrDict &kargs) {
  auto prim = std::make_shared<Primitive>(op_name);
  if (!kargs.empty()) {
    HashMap<std::string, ValuePtr> attrs;
    for (auto &[k, v] : kargs) {
      attrs[k] = v->GetValue();
    }
    (void)prim->SetAttrs(attrs);
  }
  AnfNodePtrList inputs(args.size() + 1);
  inputs[0] = NewValueNode(prim);
  (void)std::transform(args.cbegin(), args.cend(), inputs.begin() + 1,
                       [](const NodePtr &node) { return node->as<AnfNodePtr>(); });
  auto node = NewNode(NewCNode(inputs));
  infer_->InferOp(node, prim, args);
  return node;
}

NodePtr MindirEmitter::CastEmitFunc(const std::string &op_name, const NodePtrList &args, const NodePtrDict &kargs) {
  // args:[x, dst_type]
  if (args.size() != 2) {
    MS_LOG_EXCEPTION << "Cast should have 2 args, but got " << args.size();
  }
  auto prim = std::make_shared<Primitive>("Cast");
  auto type = args[1]->GetValue();
  (void)prim->set_attr("dst_type", type);
  AnfNodePtrList inputs(2);
  inputs[0] = NewValueNode(prim);
  inputs[1] = args[0]->as<AnfNodePtr>();
  auto node = NewNode(NewCNode(inputs));
  NodePtrList new_args{args[0]};
  infer_->InferOp(node, prim, new_args);
  return node;
}

NodePtr MindirEmitter::ReduceSumEmitFunc(const std::string &op_name, const NodePtrList &args,
                                         const NodePtrDict &kargs) {
  // args:[x, axis, keep_dims]
  if (args.size() != 4) {
    MS_LOG_EXCEPTION << "ReduceSum should have 4 args, but got " << args.size();
  }
  auto prim = std::make_shared<Primitive>("ReduceSum");
  (void)prim->set_attr("keep_dims", args[2]->GetValue());
  (void)prim->set_attr("skip_mode", args[3]->GetValue());

  AnfNodePtrList inputs(3);
  inputs[0] = NewValueNode(prim);
  inputs[1] = args[0]->as<AnfNodePtr>();
  inputs[2] = args[1]->as<AnfNodePtr>();
  auto node = NewNode(NewCNode(inputs));
  NodePtrList new_args(args.cbegin(), args.cbegin() + 2);
  infer_->InferOp(node, prim, new_args);
  return node;
}
}  // namespace mindspore::graphkernel::expander
