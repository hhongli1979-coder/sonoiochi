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
#include "tools/converter/parser/tf/tf_biasadd_parser.h"
#include <string>
#include <memory>
#include <map>
#include <vector>
#include "tools/converter/parser/tf/tf_node_parser_registry.h"
#include "c_ops/bias_add.h"

namespace mindspore {
namespace lite {

mindspore::PrimitiveC *TFBiasAddParser::ParseMS(const tensorflow::NodeDef &tf_op,
                                                const std::map<string, const tensorflow::NodeDef *> &tf_node_map,
                                                PrimitiveC **primitiveC, std::vector<std::string> *inputs,
                                                int *output_size) {
  auto primitive_c = new (std::nothrow) mindspore::BiasAdd;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new BiasAdd failed";
    return nullptr;
  }
  // set_format is not need to set
  *output_size = 1;
  if (AddOpInput(tf_op, 0, inputs) != RET_OK || AddOpInput(tf_op, 1, inputs) != RET_OK) {
    MS_LOG(ERROR) << "add op input failed";
    return nullptr;
  }

<<<<<<< HEAD
  *output_size = 1;
  auto status = AddOpInput(tf_op, 0, inputs);
  if (status != RET_OK) {
    return status;
  }
  status = AddOpInput(tf_op, 1, inputs);
  return status;
=======
  return primitive_c;
>>>>>>> 25a9002ca... IR unify| commits merge to one
}

TFNodeRegistrar g_tfBiasAddParser("BiasAdd", new TFBiasAddParser());
}  // namespace lite
}  // namespace mindspore
