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

#ifndef MINDSPORE_LITE_EXTENDRT_GRAPH_COMPILER_COMPILE_RESULT_H_
#define MINDSPORE_LITE_EXTENDRT_GRAPH_COMPILER_COMPILE_RESULT_H_
#include <string>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <vector>
#include "src/extendrt/tensor.h"
#include "include/model.h"
#include "ops/base_operator.h"
#include "utils/hash_map.h"
#include "include/api/status.h"

namespace mindspore {
namespace infer {
namespace {
const std::string tab = "  ";

inline std::string GenIndent(int indent) {
  std::ostringstream oss;
  for (int i = 0; i < indent; i++) {
    oss << tab;
  }
  return oss.str();
}

inline std::string DumpIntShape(const std::vector<int> &shape) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < shape.size(); i++) {
    oss << shape[i];
    if (i < shape.size() - 1) {
      oss << ", ";
    }
  }
  oss << "]";
  return oss.str();
}

inline std::string DumpTensor(const Tensor *tensor, int indent = 0) {
  std::ostringstream oss;
  oss << GenIndent(indent) << "Tensor <name:" << tensor->tensor_name() << ", dtype:" << tensor->data_type()
      << ", format:" << tensor->format() << ", shape:" << DumpIntShape(tensor->shape()) << ">";
  return oss.str();
}
}  // namespace

class CompileNode {
 public:
  void AppendInputTensor(Tensor *tensor) {
    if (tensor->tensor_name().empty()) {
      tensor->set_tensor_name(this->name_ + "_in_" + std::to_string(this->inputs_.size()));
    }
    this->inputs_.emplace_back(tensor);
  }

  void AppendOutputTensor(Tensor *tensor) {
    if (tensor->tensor_name().empty()) {
      tensor->set_tensor_name(this->name_ + "_out_" + std::to_string(this->inputs_.size()));
    }
    this->outputs_.emplace_back(tensor);
  }

  std::string Dump(int indent = 0) const {
    std::ostringstream oss;
    oss << GenIndent(indent) << "CompileNode <name:" << name_ << ", type:" << type_ << "> {" << std::endl;
    oss << GenIndent(indent + 1) << "inputs: [" << std::endl;
    for (auto &input : inputs_) {
      oss << DumpTensor(input, indent + 2) << std::endl;
    }
    oss << GenIndent(indent + 1) << "]" << std::endl;
    oss << GenIndent(indent + 1) << "outputs: [" << std::endl;
    for (auto &output : outputs_) {
      oss << DumpTensor(output, indent + 2) << std::endl;
    }
    oss << GenIndent(indent + 1) << "]" << std::endl;
    oss << GenIndent(indent) << "}";
    return oss.str();
  }

  std::string name_;
  std::string type_;
  std::shared_ptr<ops::BaseOperator> base_operator_;
  std::vector<Tensor *> inputs_;
  std::vector<Tensor *> outputs_;
};
using CompileNodePtr = std::shared_ptr<CompileNode>;

class CompileResult {
 public:
  CompileNodePtr GetNode(const std::string &name) {
    auto iter = node_map_.find(name);
    if (iter == node_map_.end()) {
      return nullptr;
    } else {
      return iter->second;
    }
  }

  CompileNodePtr GetArgNode(const std::string &name) {
    auto iter = arg_node_map_.find(name);
    if (iter == arg_node_map_.end()) {
      return nullptr;
    } else {
      return iter->second;
    }
  }

  StatusCode AppendNode(const CompileNodePtr &node) {
    if (node == nullptr) {
      MS_LOG(ERROR) << "Input node is nullptr";
      return kLiteInputParamInvalid;
    }
    const std::string &node_name = node->name_;
    auto iter = node_map_.find(node_name);
    if (iter != node_map_.end()) {
      MS_LOG(ERROR) << "Duplicated node name : " << node_name;
      return kLiteError;
    }
    node_map_[node_name] = node;
    nodes_.emplace_back(node);
    return kSuccess;
  }

  StatusCode AppendArgNode(const CompileNodePtr &node) {
    if (node == nullptr) {
      MS_LOG(ERROR) << "Input node is nullptr";
      return kLiteInputParamInvalid;
    }
    const std::string &node_name = node->name_;
    auto iter = arg_node_map_.find(node_name);
    if (iter != arg_node_map_.end()) {
      MS_LOG(ERROR) << "Duplicated node name : " << node_name;
      return kLiteError;
    }
    arg_node_map_[node_name] = node;
    arg_nodes_.emplace_back(node);
    return kSuccess;
  }

  StatusCode AppendTensor(Tensor *tensor) {
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Input tensor is nullptr";
      return kLiteInputParamInvalid;
    }
    const auto &tensor_name = tensor->tensor_name();
    auto iter = tensor_map_.find(tensor_name);

    if (iter != tensor_map_.end()) {
      MS_LOG(ERROR) << "Duplicated tensor name : " << tensor_name;
      return kLiteError;
    }
    tensors_.emplace_back(tensor);
    tensor_map_[tensor_name] = tensor;

    return kSuccess;
  }

  StatusCode AppendInputTensor(Tensor *tensor, bool is_borrow = false) {
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Input tensor is nullptr";
      return kLiteInputParamInvalid;
    }
    if (tensor->tensor_name().empty()) {
      MS_LOG(ERROR) << "Input tensor has no name";
      return kLiteError;
    }
    if (!is_borrow) {
      return AppendTensor(tensor);
    }
    inputs_.emplace_back(tensor);
    return kSuccess;
  }

  StatusCode AppendOutputTensor(Tensor *tensor, bool is_borrow = false) {
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Input tensor is nullptr";
      return kLiteInputParamInvalid;
    }
    if (tensor->tensor_name().empty()) {
      tensor->set_tensor_name("graph_out_" + std::to_string(this->outputs_.size()));
    }
    if (!is_borrow) {
      return AppendTensor(tensor);
    }
    outputs_.emplace_back(tensor);
    return kSuccess;
  }

  StatusCode AppendNodeInputTensor(const CompileNodePtr &lite_node, Tensor *tensor, bool is_borrow = false) {
    if (lite_node == nullptr) {
      MS_LOG(ERROR) << "Input lite_node is nullptr";
      return kLiteInputParamInvalid;
    }
    return AppendNodeInputTensor(lite_node->name_, tensor, is_borrow);
  }

  StatusCode AppendNodeInputTensor(const std::string &node_name, Tensor *tensor, bool is_borrow = false) {
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Input tensor is nullptr";
      return kLiteInputParamInvalid;
    }

    auto iter = node_map_.find(node_name);
    if (iter == node_map_.end()) {
      MS_LOG(ERROR) << "CompileNode not belong to this graph, node: " << node_name;
      return kLiteError;
    }
    iter->second->AppendInputTensor(tensor);
    if (!is_borrow) {
      return AppendTensor(tensor);
    }
    return kSuccess;
  }

  StatusCode AppendNodeOutputTensor(const CompileNodePtr &lite_node, Tensor *tensor, bool is_borrow = false) {
    if (lite_node == nullptr) {
      MS_LOG(ERROR) << "Input lite_node is nullptr";
      return kLiteInputParamInvalid;
    }
    return AppendNodeOutputTensor(lite_node->name_, tensor, is_borrow);
  }

  StatusCode AppendNodeOutputTensor(const std::string &node_name, Tensor *tensor, bool is_borrow = false) {
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Input tensor is nullptr";
      return kLiteInputParamInvalid;
    }

    auto iter = node_map_.find(node_name);
    if (iter == node_map_.end()) {
      MS_LOG(ERROR) << "CompileNode not belong to this graph, node: " << node_name;
      return kLiteError;
    }
    iter->second->AppendOutputTensor(tensor);
    if (!is_borrow) {
      return AppendTensor(tensor);
    }
    return kSuccess;
  }

  std::string Dump(int indent = 0) const {
    std::ostringstream oss;
    oss << GenIndent(indent) << "CompileResult {" << std::endl;
    oss << GenIndent(indent + 1) << "nodes: [" << std::endl;
    for (auto &node : nodes_) {
      oss << node->Dump(indent + 2) << std::endl;
    }
    oss << GenIndent(indent + 1) << "]" << std::endl;
    oss << GenIndent(indent + 1) << "inputs: [" << std::endl;
    for (auto &input : inputs_) {
      oss << DumpTensor(input, indent + 2) << std::endl;
    }
    oss << GenIndent(indent + 1) << "]" << std::endl;
    oss << GenIndent(indent + 1) << "outputs: [" << std::endl;
    for (auto &output : outputs_) {
      oss << DumpTensor(output, indent + 2) << std::endl;
    }
    oss << GenIndent(indent + 1) << "]" << std::endl;
    oss << GenIndent(indent + 1) << "tensors: [" << std::endl;
    for (auto &tensor : tensors_) {
      oss << DumpTensor(tensor, indent + 2) << std::endl;
    }
    oss << GenIndent(indent + 1) << "]" << std::endl;
    oss << GenIndent(indent) << "}" << std::endl;
    return oss.str();
  }

  std::vector<CompileNodePtr> nodes_{};
  std::vector<Tensor *> tensors_{};
  std::vector<Tensor *> inputs_{};
  std::vector<Tensor *> outputs_{};
  HashMap<std::string, CompileNodePtr> node_map_{};
  HashMap<std::string, Tensor *> tensor_map_{};
  std::vector<CompileNodePtr> param_nodes_{};
  std::vector<CompileNodePtr> return_nodes_{};
  std::vector<CompileNodePtr> arg_nodes_{};
  HashMap<std::string, CompileNodePtr> arg_node_map_{};
};
using CompileResultPtr = std::shared_ptr<CompileResult>;
}  // namespace infer
}  // namespace mindspore

#endif
