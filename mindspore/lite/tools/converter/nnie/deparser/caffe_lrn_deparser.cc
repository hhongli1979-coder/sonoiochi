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

#include "deparser/caffe_lrn_deparser.h"
#include <memory>
#include <string>
#include "ops/lrn.h"

namespace mindspore {
namespace lite {
STATUS CaffeLRNDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                 const CNodePtrList &output_cnodes) {
  auto lrn_prim = utils::cast<std::shared_ptr<mindspore::ops::LRN>>(prim);
  MS_ASSERT(lrn_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("LRN");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto lrn_param = layer_param->mutable_lrn_param();
  auto local_size = lrn_prim->get_depth_radius() * 2 + 1;
  lrn_param->set_local_size(local_size);
  lrn_param->set_alpha(lrn_prim->get_alpha() * local_size);
  lrn_param->set_beta(lrn_prim->get_beta());

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeLRNDeparser("LRN", new CaffeLRNDeparser());
}  // namespace lite
}  // namespace mindspore
