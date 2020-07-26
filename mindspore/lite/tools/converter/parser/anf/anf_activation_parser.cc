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
#include "tools/converter/parser/anf/anf_activation_parser.h"
#include <vector>
#include <memory>
#include "tools/converter/parser/anf/anf_node_parser_registry.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"

namespace mindspore::lite {
int mindspore::lite::AnfActivationParser::Parse(mindspore::CNodePtr cnodePtr, schema::CNodeT *node,
                                                std::vector<schema::TensorT *> *outputs) {
  auto p = GetCNodePrimitive(cnodePtr);
  auto attr = std::make_unique<schema::ActivationT>();
  if (p->name() == "ReLU") {
    attr->type = schema::ActivationType_RELU;
  } else if (p->name() == "Sigmoid") {
    attr->type = schema::ActivationType_SIGMOID;
  }

  node->nodeType = schema::NodeType_CNode;
  node->primitive = std::make_unique<schema::PrimitiveT>();
  node->primitive->value.type = schema::PrimitiveType_Activation;
  node->primitive->value.value = attr.release();
  return 0;
}
AnfNodeParserRegistrar anfReLUParser("ReLU", new AnfActivationParser());
AnfNodeParserRegistrar anfSigmoidParser("Sigmoid", new AnfActivationParser());
}  // namespace mindspore::lite
