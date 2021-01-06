/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
<<<<<<< HEAD
#include "tools/converter/parser/tf/tf_reverse_sequence_parser.h"
=======
>>>>>>> 25a9002ca... IR unify| commits merge to one
#include <string>
#include <memory>
#include <map>
#include <vector>
<<<<<<< HEAD
=======
#include "c_ops/reverse_sequence.h"
#include "tools/converter/parser/tf/tf_reverse_sequence_parser.h"
>>>>>>> 25a9002ca... IR unify| commits merge to one
#include "tools/converter/parser/tf/tf_node_parser_registry.h"

namespace mindspore {
namespace lite {
<<<<<<< HEAD
STATUS TFReverseSequenceParser::Parse(const tensorflow::NodeDef &tf_op,
                                      const std::map<string, const tensorflow::NodeDef *> &tf_node_map,
                                      PrimitiveC **primitiveC, std::vector<std::string> *inputs, int *output_size) {
  MS_LOG(INFO) << "TF ReverseSequenceParser";
  if (primitiveC == nullptr || output_size == nullptr) {
    MS_LOG(ERROR) << "primitiveC is nullptr";
    return RET_NULL_PTR;
  }

  auto primitive = std::make_unique<schema::PrimitiveT>();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "New PrimitiveT failed";
    return RET_NULL_PTR;
  }
  auto attr = std::make_unique<schema::ReverseSequenceT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new attr failed";
    return RET_NULL_PTR;
=======

mindspore::PrimitiveC *TFReverseSequenceParser::ParseMS(
  const tensorflow::NodeDef &tf_op, const std::map<string, const tensorflow::NodeDef *> &tf_node_map,
  PrimitiveC **primitiveC, std::vector<std::string> *inputs, int *output_size) {
  MS_LOG(INFO) << "TF ReverseSequenceParser";
  if (primitiveC == nullptr || output_size == nullptr) {
    MS_LOG(ERROR) << "primitiveC is nullptr";
    return nullptr;
  }
  auto primitive = new (std::nothrow) mindspore::ReverseSequence;
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "New ReverseSequenceParser failed";
    return nullptr;
>>>>>>> 25a9002ca... IR unify| commits merge to one
  }

  tensorflow::AttrValue attr_value;
  if (!TensorFlowUtils::FindAttrValue(tf_op, "batch_dim", &attr_value)) {
    MS_LOG(ERROR) << "The batch_dim attr should be specified";
<<<<<<< HEAD
    return RET_ERROR;
  }
  attr->batchAxis = attr_value.i();
  if (!TensorFlowUtils::FindAttrValue(tf_op, "seq_dim", &attr_value)) {
    MS_LOG(ERROR) << "The seq_dim attr should be specified";
    return RET_ERROR;
  }
  attr->seqAxis = attr_value.i();

  primitive->value.type = schema::PrimitiveType_ReverseSequence;
  primitive->value.value = attr.release();
  *primitiveC = PrimitiveC::Create(primitive.release());
  if (*primitiveC == nullptr) {
    MS_LOG(ERROR) << "primitiveC is nullptr";
    return RET_ERROR;
  }

  *output_size = 1;
  return AddOpInput(tf_op, 0, inputs);
}
=======
    return nullptr;
  }
  primitive->set_batch_dim(attr_value.i());
  if (!TensorFlowUtils::FindAttrValue(tf_op, "seq_dim", &attr_value)) {
    MS_LOG(ERROR) << "The seq_dim attr should be specified";
    return nullptr;
  }
  primitive->set_seq_dim(attr_value.i());

  *output_size = 1;
  auto status = AddOpInput(tf_op, 0, inputs);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "add op input is failed!";
    return nullptr;
  }
  return primitive;
}

>>>>>>> 25a9002ca... IR unify| commits merge to one
TFNodeRegistrar g_tfReverseSequenceParser("ReverseSequence", new TFReverseSequenceParser());
}  // namespace lite
}  // namespace mindspore
