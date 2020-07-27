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
#include "anf_softmax_cross_entropy_parser.h"
#include "anf_node_parser_registry.h"
#include "ir/func_graph.h"
#include "ir/primitive_base.h"

namespace mindspore::lite {
int mindspore::lite::AnfSoftmaxCrossEntropyParser::Parse(mindspore::CNodePtr cnodePtr, schema::CNodeT *node,
                                             std::vector<schema::TensorT *> *outputs) {
  auto attr = std::make_unique<schema::SoftmaxCrossEntropyT>();
  attr->axis = {0};

  node->nodeType = schema::NodeType_CNode;
  node->primitive = std::make_unique<schema::PrimitiveT>();
  node->primitive->value.type = schema::PrimitiveType_SoftmaxCrossEntropy;
  node->primitive->value.value = attr.release();
  return 0;
}

AnfNodeParserRegistrar anfSoftmaxCrossEntropyParser("SoftmaxCrossEntropyParserWithLogits", new AnfSoftmaxCrossEntropyParser());
}  // namespace mindspore::lite
