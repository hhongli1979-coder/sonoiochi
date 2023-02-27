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

#include "src/extendrt/graph_compiler/compile_result_builder.h"
#include "src/extendrt/graph_compiler/anfnode_tensor_adapter.h"
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"
#include "ops/core_ops.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"

using AbstractBasePtr = mindspore::abstract::AbstractBasePtr;
using AbstractTensorPtr = mindspore::abstract::AbstractTensorPtr;
using AbstractSequencePtr = mindspore::abstract::AbstractSequencePtr;

namespace mindspore {
namespace infer {
void CompileResultBuilder::RearrangeInputTensor(Tensor *dst_idx, Tensor *src_idx) {
  for (auto &lite_node : graph_->nodes_) {
    if (lite_node == nullptr) {
      continue;
    }
    for (size_t i = 0; i < lite_node->inputs_.size(); i++) {
      if (graph_->inputs_[i] == src_idx) {
        graph_->inputs_[i] = dst_idx;
      }
    }
  }
}

StatusCode CompileResultBuilder::IsIsolateNode(size_t index) {
  if (index >= graph_->nodes_.size()) {
    MS_LOG(ERROR) << "`index` out of range. `index`:" << index << ", range:" << graph_->nodes_.size();
    return kLiteError;
  }
  auto &lite_node = graph_->nodes_[index];
  if (lite_node == nullptr) {
    MS_LOG(ERROR) << "Node at `index` is nullptr";
    return kLiteError;
  }
  return kLiteError;
}

StatusCode CompileResultBuilder::RemoveIsolateNode() { return kLiteError; }

StatusCode CompileResultBuilder::RemoveTensor(size_t index) { return kLiteError; }

StatusCode CompileResultBuilder::RemoveIsolateTensor() {
  for (auto iter = graph_->tensors_.begin(); iter != graph_->tensors_.end();) {
  }
  return kLiteError;
}

StatusCode CompileResultBuilder::HandleMakeSeqNode() {
  for (auto iter = graph_->nodes_.begin(); iter != graph_->nodes_.end();) {
    auto &node = *iter;
    if (node->type_ != prim::kMakeTuple && node->type_ != prim::kMakeList) {
      iter++;
      continue;
    }
    MS_LOG(INFO) << "Handling make sequence node: " << node->name_;
    auto tensor_number = node->inputs_.size();
    if (tensor_number != node->outputs_.size()) {
      MS_LOG(ERROR) << "MakeSequence node should has same number of inputs and outputs, but got " << tensor_number
                    << " inputs and " << node->outputs_.size() << " outputs.";
      return kLiteError;
    }
    for (size_t i = 0; i < tensor_number; i++) {
      this->RearrangeInputTensor(node->inputs_[i], node->outputs_[i]);
    }
    iter = graph_->nodes_.erase(iter);
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::HandleDependNode() {
  for (auto iter = graph_->nodes_.begin(); iter != graph_->nodes_.end();) {
    auto &node = *iter;
    if (node->type_ != prim::kDepend) {
      iter++;
      continue;
    }
    MS_LOG(INFO) << "Handling Depend node: " << node->name_;
    if (node->inputs_.size() != 2) {
      MS_LOG(ERROR) << "Depend node should has 2 inputs, but got " << node->inputs_.size();
      return kLiteError;
    }
    if (node->outputs_.size() != 1) {
      MS_LOG(ERROR) << "Depend node should has 1 outputs, but got " << node->outputs_.size();
      return kLiteError;
    }
    this->RearrangeInputTensor(node->inputs_[0], node->outputs_[0]);
    iter = graph_->nodes_.erase(iter);
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::HandleSeqGetItemNode() {
  for (auto iter = graph_->nodes_.begin(); iter != graph_->nodes_.end();) {
    auto &node = *iter;
    if (node->type_ != prim::kTupleGetItem && node->type_ != prim::kListGetItem && node->type_ != prim::kArrayGetItem &&
        node->type_ != prim::kSliceGetItem) {
      iter++;
      continue;
    }
    MS_LOG(INFO) << "Handling GetItem node: " << node->name_;
    if (node->inputs_.size() != 2) {
      MS_LOG(ERROR) << "GetItem node should has 2 inputs, but got " << node->inputs_.size();
      return kLiteError;
    }
    if (node->outputs_.size() != 1) {
      MS_LOG(ERROR) << "GetItem node should has 1 outputs, but got " << node->outputs_.size();
      return kLiteError;
    }
    auto index_tensor = node->inputs_[1];
    if (index_tensor->data() == nullptr) {
      MS_LOG(ERROR) << "`index_tensor` of GetItem should be a const tensor, but has no data.";
      return kLiteError;
    }
    if (index_tensor->data_type() == kNumberTypeInt32) {
      auto idx = reinterpret_cast<int32_t *>(index_tensor->data())[0];
      this->RearrangeInputTensor(node->inputs_[idx], node->outputs_[0]);
    } else if (index_tensor->data_type() == kNumberTypeInt64) {
      auto idx = reinterpret_cast<int64_t *>(index_tensor->data())[0];
      this->RearrangeInputTensor(node->inputs_[idx], node->outputs_[0]);
    } else {
      MS_LOG(ERROR) << "`index_tensor` of GetItem should be a const tensor with int data type, but got "
                    << index_tensor->data_type();
      return kLiteError;
    }
    iter = graph_->nodes_.erase(iter);
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::BuildInputs(const AnfNodePtrList &inputs) {
  MS_ASSERT(graph_ != nullptr);
  std::vector<Tensor *> results;
  graph_->inputs_.clear();
  graph_->arg_nodes_.clear();
  for (auto &input : inputs) {
    results.clear();
    auto ret = CreateTensorsFromAbstract(input->abstract(), &results);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Create tensors from abstract of segments input failed, input : "
                    << input->fullname_with_scope();
      return ret;
    }
    auto arg_node = std::make_shared<CompileNode>();
    arg_node->name_ = input->fullname_with_scope();
    ret = graph_->AppendArgNode(arg_node);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Append input lite-node to graph failed, input : " << input->fullname_with_scope();
      return ret;
    }
    for (auto &result : results) {
      arg_node->AppendOutputTensor(result);
      ret = graph_->AppendInputTensor(result);
      if (ret != kSuccess) {
        MS_LOG(ERROR) << "Append output tensor to argument node failed, node: " << input->fullname_with_scope();
        return ret;
      }
    }
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::BuildNodes(const GraphSegmentPtr &graph_segment) {
  MS_ASSERT(graph_ != nullptr);
  graph_->nodes_.clear();
  graph_->node_map_.clear();
  for (auto &node : graph_segment->nodes_) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto ret = CreateAndAppendNode(utils::cast<CNodePtr>(node));
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Create lite node from cnode failed : " << node;
      return ret;
    }
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::BuildOutputs(const AnfNodePtrList &outputs) {
  MS_ASSERT(graph_ != nullptr);
  graph_->outputs_.clear();
  for (auto &output : outputs) {
    auto out_cnode = utils::cast<CNodePtr>(output);
    if (out_cnode == nullptr) {
      MS_LOG(ERROR) << "Outputs should be a CNode vector, but got " << output->Type() << " type element.";
      return kLiteError;
    }
    for (auto &input : out_cnode->inputs()) {
      if (!utils::isa<CNodePtr>(input)) {
        continue;
      }
      auto lite_node = graph_->GetNode(input->fullname_with_scope());
      if (lite_node == nullptr) {
        continue;
      }
      for (auto &tensor : lite_node->outputs_) {
        auto ret = graph_->AppendOutputTensor(tensor, true);
        if (ret != kSuccess) {
          MS_LOG(ERROR) << "Append output tensor to graph failed, output: " << out_cnode->fullname_with_scope();
          return ret;
        }
      }
    }
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::OptimizeGraph() {
  MS_ASSERT(graph_ != nullptr);
  auto ret = HandleDependNode();
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Handle Depend node failed";
    return ret;
  }
  ret = HandleMakeSeqNode();
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Handle Make Sequence node failed";
    return ret;
  }
  ret = HandleSeqGetItemNode();
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Handle Sequence-Getitem node failed";
    return ret;
  }
  return kSuccess;
}

CompileResultPtr CompileResultBuilder::Build(const GraphSegmentPtr &graph_segment, const AnfNodePtrList &inputs,
                                             const AnfNodePtrList &outputs) {
  graph_ = std::make_shared<CompileResult>();
  if (BuildInputs(inputs) != kSuccess) {
    MS_LOG(ERROR) << "Build graph inputs failed";
    return nullptr;
  }
  if (BuildNodes(graph_segment) != kSuccess) {
    MS_LOG(ERROR) << "Build graph nodes failed";
    return nullptr;
  }
  if (BuildOutputs(outputs) != kSuccess) {
    MS_LOG(ERROR) << "Build graph outputs failed";
    return nullptr;
  }
  if (OptimizeGraph() != kSuccess) {
    MS_LOG(ERROR) << "Optimize graph failed";
    return nullptr;
  }
  return graph_;
}

StatusCode CompileResultBuilder::AppendInputCNodeToInputs(const CNodePtr &cnode, const CompileNodePtr &lite_node) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "Input cnode is nullptr.";
    return kLiteInputParamInvalid;
  }
  if (lite_node == nullptr) {
    MS_LOG(ERROR) << "Input lite_node is nullptr.";
    return kLiteInputParamInvalid;
  }
  auto input_node = graph_->GetNode(cnode->fullname_with_scope());
  if (input_node == nullptr) {
    input_node = graph_->GetArgNode(cnode->fullname_with_scope());
  }
  if (input_node == nullptr) {
    MS_LOG(ERROR) << "Can not find input lite-node in graph, node: " << cnode->fullname_with_scope();
    return kLiteError;
  }
  for (auto &input_node_output : input_node->outputs_) {
    auto ret = graph_->AppendNodeInputTensor(lite_node, input_node_output, true);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Append input tensor for node failed, node: " << lite_node->name_;
      return ret;
    }
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::AppendInputParameterToInputs(const ParameterPtr &param_node,
                                                              const CompileNodePtr &lite_node) {
  if (param_node == nullptr) {
    MS_LOG(ERROR) << "Input param_node is nullptr.";
    return kLiteInputParamInvalid;
  }
  if (lite_node == nullptr) {
    MS_LOG(ERROR) << "Input lite_node is nullptr.";
    return kLiteInputParamInvalid;
  }
  auto arg_node = graph_->GetArgNode(param_node->fullname_with_scope());
  if (arg_node != nullptr) {
    for (auto &output : arg_node->outputs_) {
      auto ret = graph_->AppendNodeInputTensor(lite_node, output, true);
      if (ret != kSuccess) {
        MS_LOG(ERROR) << "Append input tensor for node failed, node: " << lite_node->name_;
        return ret;
      }
    }
    return kSuccess;
  }
  auto tensor = TensorAdapter::Convert2Tensor(param_node);
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Create tensor from Parameter failed.";
    return kLiteError;
  }
  // todo
  // if (prim->GetAttr(mindspore::ops::kFormat) == nullptr && !param_node->has_default()) {
  //   auto func_graph = cnode->func_graph();
  //   MS_CHECK_TRUE_MSG(func_graph != nullptr, RET_ERROR, "The func graph is nullptr");
  //   auto input_format = func_graph->get_attr(kInputFormat);
  //   adapter->format_ = input_format != nullptr ? GetValue<int>(input_format) : static_cast<int>(Format::NHWC);
  // }
  // if (prim->GetAttr(mindspore::ops::kFormat) != nullptr) {
  //   auto value = prim->GetAttr(mindspore::ops::kFormat);
  //   if (value->isa<mindspore::Int64Imm>()) {
  //     adapter->format_ = GetValue<int64_t>(value);
  //   }
  // }
  // QuantParamHolderPtr quant_param_holder =
  //   prim->GetAttr("quant_params") == nullptr ? nullptr : prim->GetAttr("quant_params")->cast<QuantParamHolderPtr>();
  // if (quant_param_holder != nullptr && quant_param_holder->enable_huffman_code() &&
  //     adapter->data_type_ == kNumberTypeInt8) {
  //   adapter->enable_huffman_code_ = true;
  // }
  auto ret = graph_->AppendNodeInputTensor(lite_node, tensor);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Append input tensor for node failed, node: " << lite_node->name_;
    return ret;
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::AppendInputValueNodeToInputs(const ValueNodePtr &value_node,
                                                              const CompileNodePtr &lite_node) {
  if (value_node == nullptr) {
    MS_LOG(ERROR) << "Input value_node is nullptr.";
    return kLiteInputParamInvalid;
  }
  if (lite_node == nullptr) {
    MS_LOG(ERROR) << "Input lite_node is nullptr.";
    return kLiteInputParamInvalid;
  }
  auto tensor = TensorAdapter::Convert2Tensor(value_node);
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Create tensor from ValueNode failed.";
    return kLiteError;
  }
  // todo
  // if (index == kNumWeightIndex && prim->GetAttr(mindspore::ops::kFormat) != nullptr) {
  //   adapter->format_ = GetValue<int64_t>(prim->GetAttr(mindspore::ops::kFormat));
  // }
  auto ret = graph_->AppendNodeInputTensor(lite_node, tensor);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Append input tensor for node failed, node: " << lite_node->name_;
    return ret;
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::CreateAndAppendNode(const CNodePtr &cnode) {
  auto lite_node = std::make_shared<CompileNode>();
  lite_node->name_ = cnode->fullname_with_scope();
  // attrs
  auto primitive = GetValueNode<std::shared_ptr<Primitive>>(cnode->input(0));
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "Node has no primitive, first input of cnode(" << cnode->fullname_with_scope()
                  << ") is : " << cnode->input(0);
    return kLiteError;
  }
  lite_node->type_ = primitive->name();
  ops::PrimitiveCPtr primc{nullptr};
  if (utils::isa<ops::PrimitiveCPtr>(primitive)) {
    primc = utils::cast<ops::PrimitiveCPtr>(primitive);
  } else {
    static auto ops_primc_fns = ops::OpPrimCRegister::GetInstance().GetPrimCMap();
    auto primc_creator_iter = ops_primc_fns.find(lite_node->type_);
    if (primc_creator_iter == ops_primc_fns.end()) {
      MS_LOG(ERROR) << "Can not find primitive_c create function for: " << lite_node->type_;
      return kLiteNotSupport;
    }
    primc = primc_creator_iter->second();
    if (primc == nullptr) {
      MS_LOG(ERROR) << "Create primitive_c failed, type: " << lite_node->type_;
      return kLiteError;
    }
    primc->SetAttrs(primitive->attrs());
  }
  static auto baseops_fns = ops::OperatorRegister::GetInstance().GetOperatorMap();
  auto baseops_creator_iter = baseops_fns.find(lite_node->type_);
  if (baseops_creator_iter == baseops_fns.end()) {
    MS_LOG(ERROR) << "Can not find base-operator create function for: " << lite_node->type_;
    return kLiteNotSupport;
  }
  auto baseops_creator = baseops_creator_iter->second;
  lite_node->base_operator_ = baseops_creator(primc);
  if (lite_node->base_operator_ == nullptr) {
    MS_LOG(ERROR) << "Create base-operator failed, type: " << lite_node->type_;
    return kLiteError;
  }
  auto ret = graph_->AppendNode(lite_node);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Append lite_node to graph failed, node: " << lite_node->name_;
    return ret;
  }
  // inputs
  for (size_t i = 1; i < cnode->size(); i++) {
    auto &input = cnode->input(i);
    if (utils::isa<CNodePtr>(input)) {
      ret = this->AppendInputCNodeToInputs(utils::cast<CNodePtr>(input), lite_node);
    } else if (utils::isa<Parameter>(input)) {
      ret = this->AppendInputParameterToInputs(utils::cast<ParameterPtr>(input), lite_node);
    } else if (utils::isa<ValueNode>(input)) {
      ret = this->AppendInputValueNodeToInputs(utils::cast<ValueNodePtr>(input), lite_node);
    } else {
      MS_LOG(ERROR) << "Unsupported input node of cnode: " << input
                    << ", current cnode: " << cnode->fullname_with_scope();
      ret = kLiteNotSupport;
    }
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Create input tensor for cnode failed, cnode: " << cnode->fullname_with_scope();
      return ret;
    }
  }
  // outputs
  ret = BuildNodeOutputTensor(cnode, lite_node);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Create output tensors of cnode failed, cnode: " << cnode;
    return ret;
  }
  return kSuccess;
}

StatusCode CompileResultBuilder::CreateTensorsFromAbstract(const AbstractBasePtr &abstract,
                                                           std::vector<Tensor *> *results) {
  if (results == nullptr) {
    MS_LOG(ERROR) << "Result is nullptr.";
    return kLiteInputParamInvalid;
  }
  results->clear();
  // multi output abstract
  if (utils::isa<AbstractSequencePtr>(abstract)) {
    auto elements = utils::cast<AbstractSequencePtr>(abstract)->elements();
    for (auto &element : elements) {
      auto tensor = TensorAdapter::Convert2Tensor(element);
      if (tensor == nullptr) {
        MS_LOG(ERROR) << "Create tensor from abstract failed, abstract : " << element;
        return kLiteError;
      }
      results->emplace_back(tensor);
    }
    return kSuccess;
  }
  // single output abstract
  if (utils::isa<AbstractTensorPtr>(abstract)) {
    auto tensor = TensorAdapter::Convert2Tensor(abstract);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor from abstract failed, abstract : " << abstract;
      return kLiteError;
    }
    results->emplace_back(tensor);
    return kSuccess;
  }
  MS_LOG(ERROR) << "Unsupported abstract: " << abstract;
  return kLiteNotSupport;
}

StatusCode CompileResultBuilder::BuildNodeOutputTensor(const CNodePtr &cnode, const CompileNodePtr &lite_node) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "Input cnode is nullptr.";
    return kLiteInputParamInvalid;
  }
  if (lite_node == nullptr) {
    MS_LOG(ERROR) << "Input lite_node is nullptr.";
    return kLiteInputParamInvalid;
  }
  std::vector<Tensor *> results;
  auto ret = CreateTensorsFromAbstract(cnode->abstract(), &results);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Create tensors from output abstract of cnode failed, cnode : " << cnode->fullname_with_scope();
    return ret;
  }
  lite_node->outputs_.clear();
  for (auto &result : results) {
    ret = graph_->AppendNodeOutputTensor(lite_node, result);
    if (ret != kSuccess) {
      MS_LOG(ERROR) << "Append output tensor to node failed, node: " << lite_node->name_;
      return ret;
    }
  }
  return kSuccess;
}
}  // namespace infer
}  // namespace mindspore
