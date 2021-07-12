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

#include "deparser/caffe_roi_pooling_deparser.h"
#include <memory>
#include <string>
#include "ops/roi_pooling.h"

namespace mindspore {
namespace lite {
STATUS CaffeROIPoolingDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                        const CNodePtrList &output_cnodes) {
  auto pool_prim = utils::cast<std::shared_ptr<mindspore::ops::ROIPooling>>(prim);
  MS_ASSERT(pool_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("ROIPooling");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto pool_param = layer_param->mutable_roi_pooling_param();
  pool_param->set_pooled_h(pool_prim->get_pooled_h());
  pool_param->set_pooled_w(pool_prim->get_pooled_w());
  pool_param->set_spatial_scale(pool_prim->get_scale());

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeROIPoolingDeparser("ROIPooling", new CaffeROIPoolingDeparser());
}  // namespace lite
}  // namespace mindspore
