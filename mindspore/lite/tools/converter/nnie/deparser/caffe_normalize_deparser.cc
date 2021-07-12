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

#include "deparser/caffe_normalize_deparser.h"
#include <memory>
#include <string>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
STATUS CaffeNormalizeDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                       const CNodePtrList &output_cnodes) {
  auto normalize_prim = utils::cast<std::shared_ptr<ops::Custom>>(prim);
  MS_ASSERT(normalize_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Normalize");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto norm_param = layer_param->mutable_norm_param();
  if (normalize_prim->GetAttr("across_spartial") != nullptr) {
    auto across_spartial = GetValue<bool>(normalize_prim->GetAttr("across_spartial"));
    norm_param->set_across_spatial(across_spartial);
  }
  if (normalize_prim->GetAttr("channel_shared") != nullptr) {
    auto channel_shared = GetValue<bool>(normalize_prim->GetAttr("channel_shared"));
    norm_param->set_channel_shared(channel_shared);
  }
  if (normalize_prim->GetAttr("sqrt_a") != nullptr) {
    auto sqrt_a = GetValue<float>(normalize_prim->GetAttr("sqrt_a"));
    norm_param->set_sqrt_a(sqrt_a);
  }
  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeNormalizeDeparser("Normalize", new CaffeNormalizeDeparser());
}  // namespace lite
}  // namespace mindspore
