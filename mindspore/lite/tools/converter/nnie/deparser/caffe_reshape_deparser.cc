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

#include "deparser/caffe_reshape_deparser.h"
#include <vector>
#include <string>
#include <memory>
#include "ops/reshape.h"

namespace mindspore {
namespace lite {
STATUS CaffeReshapeDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                     const CNodePtrList &output_cnodes) {
  auto reshape_prim = utils::cast<std::shared_ptr<mindspore::ops::Reshape>>(prim);
  MS_ASSERT(reshape_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Reshape");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto reshape_param = layer_param->mutable_reshape_param();
  auto shape = reshape_param->mutable_shape();
  if (reshape_prim->GetAttr("shape") != nullptr) {
    auto origin_dims = GetValue<std::vector<int64_t>>(reshape_prim->GetAttr("shape"));
    for (auto &d : origin_dims) {
      shape->add_dim(d);
    }
  } else {
    MS_LOG(ERROR) << "shape attr doesn't exist.";
    return RET_ERROR;
  }
  if (prim->GetAttr("axis") != nullptr) {
    auto axis = GetValue<int32_t>(reshape_prim->GetAttr("axis"));
    reshape_param->set_axis(axis);
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeReshapeDeparser("Reshape", new CaffeReshapeDeparser());
}  // namespace lite
}  // namespace mindspore
