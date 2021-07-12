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

#include "deparser/caffe_custom_deparser.h"
#include <memory>
#include <string>
#include "common/utils.h"
#include "ops/custom.h"

namespace mindspore {
namespace lite {
STATUS CaffeCustomDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                    const CNodePtrList &output_cnodes) {
  auto custom_prim = utils::cast<std::shared_ptr<mindspore::ops::Custom>>(prim);
  MS_ASSERT(custom_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }
  layer_param->set_type("Custom");
  auto custom_param = layer_param->mutable_custom_param();
  auto attrs = custom_prim->get_attr();
  if (attrs.find("outputs_shape") == attrs.end()) {
    MS_LOG(ERROR) << "output_shape attr doesn't exist.";
    return RET_ERROR;
  }
  auto output_shape_data = attrs["outputs_shape"];
  std::string encode_str(output_shape_data.begin(), output_shape_data.end());
  auto shape_vectors = nnie::DecodeShapeFromString(encode_str);
  for (const auto &shape_vector : shape_vectors) {
    auto shape = custom_param->add_shape();
    for (const auto &dim : shape_vector) {
      shape->add_dim(dim);
    }
  }
  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeCustomDeparser("Custom", new CaffeCustomDeparser());
}  // namespace lite
}  // namespace mindspore
