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
#include "tools/converter/parser/tf/tf_reduce_parser.h"
#include <string>
#include <memory>
#include <map>
#include <vector>
#include "tools/converter/parser/tf/tf_node_parser_registry.h"
#include "c_ops/reduce.h"

namespace mindspore {
namespace lite {

mindspore::PrimitiveC *TFReduceParser::ParseMS(const tensorflow::NodeDef &tf_op,
                                               const std::map<string, const tensorflow::NodeDef *> &tf_node_map,
                                               PrimitiveC **primitiveC, std::vector<std::string> *inputs,
                                               int *output_size) {
  auto primitive_c = new (std::nothrow) mindspore::Reduce;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Reduce failed";
    return nullptr;
  }

  tensorflow::AttrValue attr_value;
  if (!TensorFlowUtils::FindAttrValue(tf_op, "keep_dims", &attr_value)) {
    MS_LOG(ERROR) << "The keep_dims attr should be specified";
    return nullptr;
  }
  if (attr_value.value_case() != tensorflow::AttrValue::kB) {
    MS_LOG(ERROR) << "the keep_dims attr of reduce should be bool type";
<<<<<<< HEAD
    return RET_ERROR;
  }
  attr->keepDims = attr_value.b();

  auto axis_node = GetConstInputNode(tf_node_map, tf_op.input(1));
  if (axis_node == nullptr) {
    MS_LOG(ERROR) << "Find Reduce input axis failed";
    return RET_ERROR;
  }
  if (!TensorFlowUtils::FindAttrValue(*axis_node, "value", &attr_value)) {
    MS_LOG(ERROR) << "The value attr should be specified";
    return RET_ERROR;
  }
  auto tensor_proto = attr_value.tensor();
  if (tensor_proto.int_val_size() > 0) {
    for (int i = 0; i < tensor_proto.int_val_size(); ++i) {
      attr->axes.push_back(tensor_proto.int_val(i));
    }
  } else {
    auto data_num = tensor_proto.tensor_content().size() / sizeof(int32_t);
    auto data = reinterpret_cast<const int32_t *>(tensor_proto.tensor_content().data());
    for (size_t i = 0; i < data_num; ++i) {
      attr->axes.push_back(data[i]);
    }
=======
    return nullptr;
>>>>>>> 25a9002ca... IR unify| commits merge to one
  }
  primitive_c->set_keep_dims(attr_value.b());

  *output_size = 1;
  if (AddOpInput(tf_op, 0, inputs) != RET_OK) {
    MS_LOG(ERROR) << "add op input failed";
    return nullptr;
  }

  return primitive_c;
}

TFNodeRegistrar g_tfSumParser("Sum", new TFReduceParser());
TFNodeRegistrar g_tfMaxParser("Max", new TFReduceParser());
TFNodeRegistrar g_tfMinParser("Min", new TFReduceParser());
TFNodeRegistrar g_tfMeanParser("Mean", new TFReduceParser());
TFNodeRegistrar g_tfProdParser("Prod", new TFReduceParser());
TFNodeRegistrar g_tfAllParser("All", new TFReduceParser());
}  // namespace lite
}  // namespace mindspore
