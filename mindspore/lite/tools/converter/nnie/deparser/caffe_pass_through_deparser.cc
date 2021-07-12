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

#include "deparser/caffe_pass_through_deparser.h"
#include <memory>
#include <string>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
STATUS CaffePassThroughDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                         const PrimitivePtr &prim, const CNodePtrList &output_cnodes) {
  auto pass_through_prim = utils::cast<std::shared_ptr<ops::Custom>>(prim);
  MS_ASSERT(pass_through_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("PassThrough");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto pass_through_param = layer_param->mutable_pass_through_param();
  auto custom_attrs = pass_through_prim->get_attr();
  if (custom_attrs.find("num_output") == custom_attrs.end()) {
    MS_LOG(ERROR) << "num_output attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("block_height") == custom_attrs.end()) {
    MS_LOG(ERROR) << "block_height attr doesn't exist.";
    return false;
  }
  if (custom_attrs.find("block_width") == custom_attrs.end()) {
    MS_LOG(ERROR) << "block_width attr doesn't exist.";
    return false;
  }
  uint32_t num_output = 0;
  auto num_output_attr = custom_attrs["num_output"];
  if (memcpy_s(&num_output, sizeof(uint32_t), num_output_attr.data(), num_output_attr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  uint32_t block_height = 0;
  auto block_height_ptr = custom_attrs["block_height"];
  if (memcpy_s(&block_height, sizeof(uint32_t), block_height_ptr.data(), block_height_ptr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }

  uint32_t block_width = 0;
  auto block_width_attr = custom_attrs["block_width"];
  if (memcpy_s(&block_width, sizeof(uint32_t), block_width_attr.data(), block_width_attr.size() * sizeof(uint8_t)) !=
      EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return false;
  }
  pass_through_param->set_num_output(num_output);
  pass_through_param->set_block_height(block_height);
  pass_through_param->set_block_width(block_width);

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffePassThroughDeparser("PassThrough", new CaffePassThroughDeparser());
}  // namespace lite
}  // namespace mindspore
