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
#include "anf_reshape_parser.h"
#include "anf_node_parser_registry.h"
#include "ir/func_graph.h"
#include "ir/primitive.h"

namespace mindspore::lite {
int mindspore::lite::AnfReshapeParser::Parse(CNodePtr cnodePtr, schema::CNodeT *node, std::vector<schema::TensorT *> *outputs) {
  auto attr = std::make_unique<schema::ReshapeT>();
  attr->format = schema::Format_NCHW;
  attr->shape = {0};

  //auto p = GetCNodePrimitive(cnodePtr);
  //auto format = GetValue<std::string>(p->GetAttr("data_format"));
  //if (format == "NCHW") {
  //    attr->format = Format_NCHW;
  //} else if (format == "NHWC") {
  //    attr->format = Format_NHWC;
  //} else {
  //    attr->format = Format_NUM_OF_FORMAT;
  //}

  //typedef Reshape TableType;
  //int32_t format;
  //std::vector<int64_t> shape;
  node->nodeType = schema::NodeType_CNode;
  //node->attr.type = OpT_Reshape;
  //node->attr.value = attr.release();
  node->primitive->value.type = schema::PrimitiveType_Reshape;
  node->primitive->value.value = attr.release();
  
  
  return 0;
}
AnfNodeParserRegistrar anfReshapeParser("Reshape", new AnfReshapeParser());
}
