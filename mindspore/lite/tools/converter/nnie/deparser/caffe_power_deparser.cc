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

#include "deparser/caffe_power_deparser.h"
#include <memory>
#include <string>
#include "ops/fusion/pow_fusion.h"

namespace mindspore {
namespace lite {
STATUS CaffePowerDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                   const CNodePtrList &output_cnodes) {
  auto power_prim = utils::cast<std::shared_ptr<mindspore::ops::PowFusion>>(prim);
  MS_ASSERT(power_prim != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Power");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto power_param = layer_param->mutable_power_param();
  if (power_prim->GetAttr("power") != nullptr) {
    power_param->set_power(GetValue<float>(power_prim->GetAttr("power")));
  }
  power_param->set_scale(power_prim->get_scale());
  power_param->set_shift((power_prim->get_shift()));

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffePowerDeparser("PowFusion", new CaffePowerDeparser());
}  // namespace lite
}  // namespace mindspore
