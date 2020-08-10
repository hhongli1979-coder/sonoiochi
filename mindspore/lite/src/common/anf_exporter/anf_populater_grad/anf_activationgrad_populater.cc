/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#include <vector>
#include <memory>
#include "src/common/anf_exporter/anf_populater_grad/anf_activationgrad_populater.h"
#include "src/common/anf_exporter/anf_populater/anf_node_populater_registry.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"

namespace mindspore::lite {
int mindspore::lite::AnfActivationGradPopulater::Parse(mindspore::CNodePtr cnodePtr, schema::CNodeT *node,
                                                       std::vector<schema::TensorT *> *outputs) {
  auto p = GetCNodePrimitive(cnodePtr);
  auto attr = std::make_unique<schema::ActivationGradT>();

  if (p->name() == "ReluGrad") {
    attr->type = schema::ActivationGradType_RELU;
  } else if (p->name() == "SigmoidGrad") {
    attr->type = schema::ActivationGradType_SIGMOID;
  } else if (p->name() == "Relu6Grad") {
    attr->type = schema::ActivationGradType_RELU6;
  }

  node->nodeType = schema::NodeType_CNode;
  node->primitive = std::make_unique<schema::PrimitiveT>();
  node->primitive->value.type = schema::PrimitiveType_ActivationGrad;
  node->primitive->value.value = attr.release();
  return 0;
}
AnfNodePopulaterRegistrar anfReLUGradParser("ReluGrad", new AnfActivationGradPopulater());
AnfNodePopulaterRegistrar anfReLU6GradParser("Relu6Grad", new AnfActivationGradPopulater());
AnfNodePopulaterRegistrar anfSigmoidGradParser("SigmoidGrad", new AnfActivationGradPopulater());
}  // namespace mindspore::lite
