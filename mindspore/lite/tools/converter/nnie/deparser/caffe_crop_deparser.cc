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

#include "deparser/caffe_crop_deparser.h"
#include <memory>
#include <string>
#include "ops/crop.h"

namespace mindspore {
namespace lite {
STATUS CaffeCropDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                  const CNodePtrList &output_cnodes) {
  auto crop_prim = utils::cast<std::shared_ptr<mindspore::ops::Crop>>(prim);
  MS_ASSERT(crop_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Crop");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto crop_param = layer_param->mutable_crop_param();
  crop_param->set_axis(static_cast<int32_t>(crop_prim->get_axis()));

  auto perm_val = crop_prim->get_offsets();
  for (auto i : perm_val) {
    crop_param->add_offset(static_cast<uint32_t>(i));
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeCropDeparser("Crop", new CaffeCropDeparser());
}  // namespace lite
}  // namespace mindspore
