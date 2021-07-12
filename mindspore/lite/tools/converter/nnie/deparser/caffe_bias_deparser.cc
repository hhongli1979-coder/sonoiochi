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

#include "deparser/caffe_bias_deparser.h"
#include <memory>
#include <string>
#include "ops/bias_add.h"

namespace mindspore {
namespace lite {
STATUS CaffeBiasDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                  const CNodePtrList &output_cnodes) {
  auto bias_prim = utils::cast<std::shared_ptr<mindspore::ops::BiasAdd>>(prim);
  MS_ASSERT(bias_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Bias");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto bias_param = layer_param->mutable_bias_param();
  if (bias_prim->GetAttr("axis") != nullptr) {
    auto axis = GetValue<int>(bias_prim->GetAttr("axis"));
    bias_param->set_axis(axis);
  }
  if (bias_prim->GetAttr("num_axes") != nullptr) {
    auto num_axes = GetValue<int>(bias_prim->GetAttr("num_axes"));
    bias_param->set_num_axes(num_axes);
  }
  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeBiasAddDeparser("BiasAdd", new CaffeBiasDeparser());
CaffeNodeDeparserRegistrar g_caffeBiasDeparser("Bias", new CaffeBiasDeparser());
}  // namespace lite
}  // namespace mindspore
