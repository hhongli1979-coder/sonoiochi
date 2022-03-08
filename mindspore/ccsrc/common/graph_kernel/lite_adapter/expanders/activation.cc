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

#include <memory>

#include "common/graph_kernel/expanders/expander_factory.h"
#include "common/graph_kernel/lite_adapter/expanders/utils.h"
#include "mindapi/base/types.h"
#include "ir/dtype.h"

namespace mindspore::graphkernel::expanders {
NodePtrList SigmoidExpand(inner::LiteGraph::GraphBuilder gb) {
  const auto &inputs = gb.Get()->inputs();
  const auto &input_x = inputs[0];
  auto dtype = input_x->type;
  tensor::TensorPtr data_one = std::make_shared<tensor::Tensor>(static_cast<double>(1.0), TypeIdToType(dtype));
  auto const_one = gb.Value(data_one);
  auto neg_x = gb.Emit("Neg", {input_x});
  auto exp_neg_x = gb.Emit("Exp", {neg_x});
  auto add_exp = gb.Emit("Add", {const_one, exp_neg_x});
  auto result = gb.Emit("RealDiv", {const_one, add_exp});
  return {result};
}

NodePtrList ReluExpand(inner::LiteGraph::GraphBuilder gb) {
  const auto &inputs = gb.Get()->inputs();
  const auto &input_x = inputs[0];
  auto dtype = input_x->type;
  tensor::TensorPtr data_zero = std::make_shared<tensor::Tensor>(static_cast<double>(0.0), TypeIdToType(dtype));
  auto const_zero = gb.Value(data_zero);
  auto greater_res = gb.Emit("Greater", {input_x, const_zero});
  auto result = gb.Emit("Select", {greater_res, input_x, const_zero});
  return {result};
}

NodePtrList GetActivationExpander(inner::LiteGraph::GraphBuilder gb, int64_t activation_type) {
  switch(activation_type) {
    case ActivationType::RELU:
      return ReluExpand(gb);
    case ActivationType::SIGMOID:
      return SigmoidExpand(gb);
    default:
      return {};
  }
}

class Activation : public OpDesc {
 public:
  Activation() {
    std::initializer_list<std::string> attrs{"activation_type"};
    (void)validators_.emplace_back(std::make_unique<CheckAttr>(attrs));
    std::initializer_list<int64_t> activation_types{ActivationType::NO_ACTIVATION, ActivationType::RELU,
                                                    ActivationType::SIGMOID};
    (void)validators_.emplace_back(std::make_unique<CheckActivationType>(activation_types));
  }
  ~Activation() = default;

 protected:
  NodePtrList Expand() override {
    auto activation_type = GetValue<int64_t>(attrs_["activation_type"]);
    return GetActivationExpander(gb, activation_type);
  }
};
OP_EXPANDER_REGISTER("Activation", Activation);
}  // namespace mindspore::graphkernel::expanders
