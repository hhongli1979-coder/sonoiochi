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
#include "tools/converter/parser/tf/tf_gather_parser.h"
#include <string>
#include <memory>
#include <map>
#include <vector>
#include "tools/converter/parser/tf/tf_node_parser_registry.h"
#include "c_ops/gather.h"

namespace mindspore {
namespace lite {
mindspore::PrimitiveC *TFGatherParser::Parse(const tensorflow::NodeDef &tf_op,
                                             const std::map<string, const tensorflow::NodeDef *> &tf_node_map,
                                             std::vector<std::string> *inputs, int *output_size) {
  auto primitive_c = new (std::nothrow) mindspore::Gather;
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Gather failed";
    return nullptr;
  }

  if (tf_op.input_size() == 3) {
    if (AddOpInput(tf_op, 2, inputs) != RET_OK) {
      MS_LOG(ERROR) << "add op input failed";
      return nullptr;
    }
  } else {
    tensorflow::AttrValue attr_value;
    if (TensorFlowUtils::FindAttrValue(tf_op, "batch_dims", &attr_value)) {
      auto batchDims = attr_value.i();
      if (batchDims != 0) {
        primitive_c->AddAttr("axis", MakeValue(batchDims));
      }
    }
  }

  *output_size = 1;
  if (AddOpInput(tf_op, 0, inputs) != RET_OK || AddOpInput(tf_op, 1, inputs) != RET_OK) {
    MS_LOG(ERROR) << "add op input failed";
    return nullptr;
  }

  return primitive_c;
}

TFNodeRegistrar g_tfGatherV2Parser("GatherV2", new TFGatherParser());
}  // namespace lite
}  // namespace mindspore
