/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "parser/caffe_custom_parser.h"
#include <memory>
#include <map>
#include <string>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
ops::PrimitiveC *CaffeCustomParser::Parse(const caffe::LayerParameter &proto, const caffe::LayerParameter &weight) {
  auto prim = std::make_unique<ops::Custom>();

  const caffe::CustomParameter &custom_param = proto.custom_param();
  if (custom_param.has_op_type()) {
    prim->set_type(custom_param.op_type());
  } else {
    MS_LOG(ERROR) << "custom op_type attr is required. ";
    return nullptr;
  }

  // set output shape attr
  std::map<std::string, std::vector<uint8_t>> custom_attrs;
  if (custom_param.shape_size() != 0) {
    std::string dims_attr_value_str;
    for (int j = 0; j < custom_param.shape_size(); j++) {
      auto output_shape = custom_param.shape(j);
      dims_attr_value_str += std::to_string(output_shape.dim_size()) + ",";
      for (auto &v : output_shape.dim()) {
        dims_attr_value_str += std::to_string(v) + ",";
      }
    }
    std::vector<uint8_t> dims_attr_value(dims_attr_value_str.begin(), dims_attr_value_str.end());
    custom_attrs["outputs_shape"] = dims_attr_value;
    prim->set_attr(custom_attrs);
  } else {
    MS_LOG(ERROR) << "custom shape attr is required. ";
    return nullptr;
  }

  return prim.release();
}

CaffeNodeRegistrar g_caffeCustomParser("Custom", new CaffeCustomParser());
}  // namespace lite
}  // namespace mindspore
