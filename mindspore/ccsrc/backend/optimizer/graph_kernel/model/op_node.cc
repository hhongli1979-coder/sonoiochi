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
#include "backend/optimizer/graph_kernel/model/op_node.h"

#include <math.h>
#include <sstream>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <functional>
#include <unordered_map>
#include <unordered_set>

#include "backend/optimizer/graph_kernel/model/node.h"

namespace mindspore {
namespace opt {
namespace graphkernel {
void PrimOp::Infer(const NodePtrList &inputs, const DAttrs &attrs) {
  this->shape = InferShape(inputs, attrs);
  this->type = InferType(inputs, attrs);
  this->format = InferFormat(inputs, attrs);
  this->attrs_ = attrs;
  SetInputs(inputs);
}

void PrimOp::Dump(std::ostringstream &os) const {
  DumpTensor(os);
  os << " = " << this->op_ << "(";
  for (size_t i = 0; i < inputs_.size(); i++) {
    inputs_[i]->DumpTensor(os);
    if (i != inputs_.size() - 1) os << ", ";
  }
  os << ")";
  std::ostringstream attr_os;
  bool has_attr = false;
  std::set<std::string> black_list = {"IsFeatureMapInputList", "IsFeatureMapOutput", "output_names", "input_names"};
  for (auto attr : attrs_) {
    if (attr.second != nullptr && black_list.count(attr.first) == 0) {
      if (has_attr) {
        attr_os << ", ";
      } else {
        has_attr = true;
      }
      attr_os << attr.first << ": " << attr.second->ToString();
    }
  }
  if (has_attr) {
    os << "  // attr {" << attr_os.str() << "}";
  }
}

template <typename TM>
TM CalcByOperator(const NodePtrList &inputs, const std::string &op) {
  std::vector<TM> inputs_tm;
  std::transform(inputs.begin(), inputs.end(), std::back_inserter(inputs_tm), [](const NodePtr &i) {
    return *static_cast<TM *>(std::static_pointer_cast<graphkernel::ConstTensorNode>(i)->data()->data_c());
  });

  std::unordered_map<std::string, std::function<TM(const std::vector<TM> &)>> func_map;
  func_map["Add"] = [](const std::vector<TM> &n) { return n[0] + n[1]; };
  func_map["Sub"] = [](const std::vector<TM> &n) { return n[0] - n[1]; };
  func_map["Mul"] = [](const std::vector<TM> &n) { return n[0] * n[1]; };
  func_map["RealDiv"] = [](const std::vector<TM> &n) { return n[0] / n[1]; };
  func_map["Neg"] = [](const std::vector<TM> &n) { return -n[0]; };
  func_map["Reciprocal"] = [](const std::vector<TM> &n) { return TM(1) / n[0]; };
  func_map["Log"] = [](const std::vector<TM> &n) { return log(n[0]); };
  func_map["Exp"] = [](const std::vector<TM> &n) { return exp(n[0]); };
  func_map["Abs"] = [](const std::vector<TM> &n) { return n[0] < TM(0) ? (-n[0]) : n[0]; };
  func_map["Sqrt"] = [](const std::vector<TM> &n) { return sqrt(n[0]); };
  func_map["Rsqrt"] = [](const std::vector<TM> &n) { return TM(1) / sqrt(n[0]); };

  return func_map[op](inputs_tm);
}

NodePtr PrimOp::InferValue(const NodePtrList &inputs, const DAttrs &attrs, const std::string &op) {
  for (auto i : inputs) {
    if (i->NodeType() != NType::Value) return nullptr;
  }
  std::unordered_set<std::string> math_ops{"Add", "Sub", "Mul", "RealDiv", "Neg",  "Reciprocal",
                                           "Log", "Exp", "Abs", "Sqrt",    "Rsqrt"};
  if (math_ops.find(op) == math_ops.end()) return nullptr;
  TypeId output_type = InferType(inputs, attrs);
  switch (output_type) {
    case TypeId::kNumberTypeUInt8: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<uint8_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeInt8: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<int8_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeInt16: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<int16_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeInt32: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<int32_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeInt64: {
      auto tsr = std::make_shared<tensor::Tensor>(CalcByOperator<int64_t>(inputs, op), TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeUInt16: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<uint16_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeUInt32: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<uint32_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeUInt64: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<int64_t>(CalcByOperator<uint64_t>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeFloat16: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<double>(CalcByOperator<float16>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeFloat32: {
      auto tsr = std::make_shared<tensor::Tensor>(static_cast<double>(CalcByOperator<float>(inputs, op)),
                                                  TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    case TypeId::kNumberTypeFloat64: {
      auto tsr = std::make_shared<tensor::Tensor>(CalcByOperator<double>(inputs, op), TypeIdToType(output_type));
      return std::make_shared<ConstTensorNode>(tsr);
    }
    default:
      return nullptr;
  }
}

void ElemwiseOp::Infer(const NodePtrList &inputs, const DAttrs &attrs) {
  PrimOp::Infer(inputs, attrs);
  auto IsBroadcast = [this](const NodePtrList &inputs) -> bool {
    for (auto &ref : inputs) {
      if (ref->shape.size() != this->shape.size()) return true;
      for (size_t i = 0; i < this->shape.size(); ++i) {
        if (ref->shape[i] != this->shape[i]) return true;
      }
    }
    return false;
  };
  compute_type_ = IsBroadcast(inputs) ? BROADCAST : ELEMWISE;
}

DShape ReduceOp::InferShape(const NodePtrList &inputs, const DAttrs &attrs) {
  auto axis = GetValue<std::vector<int64_t>>(attrs.find("axis")->second);
  auto keepdims = GetValue<bool>(attrs.find("keep_dims")->second);
  if (keepdims) {
    DShape new_shape = inputs[0]->shape;
    std::for_each(axis.begin(), axis.end(), [&new_shape](int64_t x) { new_shape[x] = 1; });
    return new_shape;
  }
  DShape new_shape;
  const auto &input_shape = inputs[0]->shape;
  for (size_t i = 0; i < input_shape.size(); i++) {
    if (std::find(input_shape.begin(), input_shape.end(), i) == input_shape.end()) {
      new_shape.emplace_back(input_shape[i]);
    }
  }
  return new_shape;
}
}  // namespace graphkernel
}  // namespace opt
}  // namespace mindspore
