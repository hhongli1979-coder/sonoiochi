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

#include "deparser/caffe_upsample_deparser.h"
#include <memory>
#include <string>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
STATUS CaffeUpsampleDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                      const CNodePtrList &output_cnodes) {
  auto upsample_prim = utils::cast<std::shared_ptr<ops::Custom>>(prim);
  MS_ASSERT(upsample_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Upsample");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto upsample_param = layer_param->mutable_upsample_param();
  auto custom_attrs = upsample_prim->get_attr();
  if (custom_attrs.find("upsample_scale") != custom_attrs.end()) {
    int32_t upsample_scale = 0;
    auto upsample_scale_attr = custom_attrs["upsample_scale"];
    if (memcpy_s(&upsample_scale, sizeof(int32_t), upsample_scale_attr.data(),
                 upsample_scale_attr.size() * sizeof(uint8_t)) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    upsample_param->set_scale(upsample_scale);
  }

  if (custom_attrs.find("upsample_h") != custom_attrs.end()) {
    int32_t upsample_h = 0;
    auto upsample_h_attr = custom_attrs["upsample_h"];
    if (memcpy_s(&upsample_h, sizeof(int32_t), upsample_h_attr.data(), upsample_h_attr.size() * sizeof(uint8_t)) !=
        EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    if (upsample_h != -1) {
      upsample_param->set_upsample_h(upsample_h);
    }
  }

  if (custom_attrs.find("upsample_w") != custom_attrs.end()) {
    int32_t upsample_w = 0;
    auto upsample_w_attr = custom_attrs["upsample_w"];
    if (memcpy_s(&upsample_w, sizeof(int32_t), upsample_w_attr.data(), upsample_w_attr.size() * sizeof(uint8_t)) !=
        EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    if (upsample_w != -1) {
      upsample_param->set_upsample_w(upsample_w);
    }
  }

  if (custom_attrs.find("scale_h") != custom_attrs.end()) {
    int32_t scale_h = 0;
    auto scale_h_attr = custom_attrs["scale_h"];
    if (memcpy_s(&scale_h, sizeof(int32_t), scale_h_attr.data(), scale_h_attr.size() * sizeof(uint8_t)) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    upsample_param->set_scale_h(scale_h);
  }

  if (custom_attrs.find("scale_w") != custom_attrs.end()) {
    int32_t scale_w = 0;
    auto scale_w_attr = custom_attrs["scale_w"];
    if (memcpy_s(&scale_w, sizeof(int32_t), scale_w_attr.data(), scale_w_attr.size() * sizeof(uint8_t)) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    upsample_param->set_scale_w(scale_w);
  }

  if (custom_attrs.find("pad_out_h") != custom_attrs.end()) {
    bool pad_out_h = false;
    auto pad_out_h_attr = custom_attrs["pad_out_h"];
    if (memcpy_s(&pad_out_h, sizeof(bool), pad_out_h_attr.data(), pad_out_h_attr.size() * sizeof(uint8_t)) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    upsample_param->set_pad_out_h(pad_out_h);
  }

  if (custom_attrs.find("pad_out_w") != custom_attrs.end()) {
    bool pad_out_w = false;
    auto pad_out_w_attr = custom_attrs["pad_out_w"];
    if (memcpy_s(&pad_out_w, sizeof(bool), pad_out_w_attr.data(), pad_out_w_attr.size() * sizeof(uint8_t)) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return false;
    }
    upsample_param->set_pad_out_w(pad_out_w);
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeUpsampleDeparser("Upsample", new CaffeUpsampleDeparser());
}  // namespace lite
}  // namespace mindspore
