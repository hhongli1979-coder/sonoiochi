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
#include "anf_reducemean_parser.h"
#include "anf_node_parser_registry.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"

namespace mindspore::lite {
int mindspore::lite::AnfReduceMeanParser::Parse(mindspore::CNodePtr cnodePtr, OpDefT *node,
                                                std::vector<TensorDefT *> *outputs) {
  auto p = GetCNodePrimitive(cnodePtr);
  auto attr = std::make_unique<ReduceT>();
  attr->mode = ReduceMode_ReduceMean;
  auto p = GetCNodePrimitive(cnodePtr);

  attr->keepDims = GetValue<bool>(p->GetAttr("keep_dims"));
  attr->axes = GetValue<std::vector<int>>(p->GetAttr("shape"));
  node->attr.type = OpT_Reduce;
  node->attr.value = attr.release();
  return 0;
}
AnfNodeParserRegistrar anfReduceMeanParser("ReduceMean", new AnfReduceMeanParser());
}  // namespace mindspore::lite
