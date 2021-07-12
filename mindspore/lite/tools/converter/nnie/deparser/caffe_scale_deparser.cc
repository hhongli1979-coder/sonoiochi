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

#include "deparser/caffe_scale_deparser.h"
#include <memory>
#include <string>
#include "ops/scale.h"

namespace mindspore {
namespace lite {
STATUS CaffeScaleDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                   const CNodePtrList &output_cnodes) {
  auto scale_prim = utils::cast<std::shared_ptr<mindspore::ops::Scale>>(prim);
  MS_ASSERT(scale_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Scale");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto scale_param = layer_param->mutable_scale_param();
  scale_param->set_axis(static_cast<int32_t>(scale_prim->get_axis()));

  if (scale_prim->GetAttr("bias_term") != nullptr) {
    scale_param->set_bias_term(GetValue<bool>(scale_prim->GetAttr("bias_term")));
  }

  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeScaleDeparser("ScaleFusion", new CaffeScaleDeparser());
}  // namespace lite
}  // namespace mindspore
