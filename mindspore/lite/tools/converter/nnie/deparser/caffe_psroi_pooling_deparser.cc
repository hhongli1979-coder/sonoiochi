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

#include "deparser/caffe_psroi_pooling_deparser.h"
#include <memory>
#include <string>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
STATUS CaffePSROIPoolingDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                          const PrimitivePtr &prim, const CNodePtrList &output_cnodes) {
  auto pool_prim = utils::cast<std::shared_ptr<ops::Custom>>(prim);
  MS_ASSERT(pool_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("PSROIPooling");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto pool_param = layer_param->mutable_psroi_pooling_param();
  auto custom_attrs = pool_prim->get_attr();
  if (custom_attrs.find("output_dim") == custom_attrs.end()) {
    MS_LOG(ERROR) << "output_dim attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("group_size") == custom_attrs.end()) {
    MS_LOG(ERROR) << "group_size attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("spatial_scale") == custom_attrs.end()) {
    MS_LOG(ERROR) << "spatial_scale attr doesn't exist.";
    return false;
  }
  int output_dim = 0;
  auto output_dim_attr = custom_attrs["output_dim"];
  if (memcpy_s(&output_dim, sizeof(int32_t), output_dim_attr.data(), output_dim_attr.size() * sizeof(uint8_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  int32_t group_size = 0;
  auto group_size_ptr = custom_attrs["group_size"];
  if (memcpy_s(&group_size, sizeof(int32_t), group_size_ptr.data(), group_size_ptr.size() * sizeof(uint8_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  float spatial_scale = 0.0;
  auto spatial_scale_attr = custom_attrs["spatial_scale"];
  if (memcpy_s(&spatial_scale, sizeof(float), spatial_scale_attr.data(), spatial_scale_attr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }
  pool_param->set_output_dim(output_dim);
  pool_param->set_group_size(group_size);
  pool_param->set_spatial_scale(spatial_scale);

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffePSROIPoolingDeparser("PSROIPooling", new CaffePSROIPoolingDeparser());
}  // namespace lite
}  // namespace mindspore
