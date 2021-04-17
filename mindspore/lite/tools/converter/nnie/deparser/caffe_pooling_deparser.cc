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

#include "tools/converter/nnie/deparser/caffe_pooling_deparser.h"
#include <memory>
#include <string>
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/fusion/max_pool_fusion.h"
#include "ops/fusion/avg_pool_fusion.h"

namespace mindspore {
namespace lite {
STATUS CaffePoolingDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim) {
  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Pooling");

  if (SetBottomTopLayer(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  if (pool_method_ == caffe::PoolingParameter::MAX) {
    auto max_pool_prim = utils::cast<std::shared_ptr<mindspore::ops::MaxPoolFusion>>(prim);
    MS_ASSERT(max_pool_prim != nullptr);
    auto max_pool_param = layer_param->mutable_pooling_param();
    auto kernel_size = max_pool_prim->get_kernel_size();
    auto stride = max_pool_prim->get_strides();
    auto pad = max_pool_prim->get_pad();
    if (kernel_size[0] == kernel_size[1]) {
      max_pool_param->set_kernel_size(kernel_size[0]);
    } else {
      max_pool_param->set_kernel_h(kernel_size[0]);
      max_pool_param->set_kernel_w(kernel_size[1]);
    }
    if (stride[0] == stride[1]) {
      max_pool_param->set_stride(stride[0]);
    } else {
      max_pool_param->set_stride_h(stride[0]);
      max_pool_param->set_stride_w(stride[1]);
    }
    if (pad[0] == pad[1]) {
      max_pool_param->set_pad(pad[0]);
    } else {
      max_pool_param->set_pad_h(pad[0]);
      max_pool_param->set_pad_w(pad[1]);
    }
    max_pool_param->set_pool(caffe::PoolingParameter_PoolMethod_MAX);
    max_pool_param->set_global_pooling(max_pool_prim->get_global());
    if (max_pool_prim->get_round_mode() == mindspore::RoundMode::FLOOR) {
      max_pool_param->set_round_mode(caffe::PoolingParameter_RoundMode_FLOOR);
    } else if (max_pool_prim->get_round_mode() == mindspore::RoundMode::CEIL) {
      max_pool_param->set_round_mode(caffe::PoolingParameter_RoundMode_CEIL);
    }
  } else if (pool_method_ == caffe::PoolingParameter::AVE) {
    auto avg_pool_prim = utils::cast<std::shared_ptr<mindspore::ops::AvgPoolFusion>>(prim);
    MS_ASSERT(avg_pool_prim != nullptr);
    auto avg_pool_param = layer_param->mutable_pooling_param();
    auto kernel_size = avg_pool_prim->get_kernel_size();
    auto stride = avg_pool_prim->get_strides();
    auto pad = avg_pool_prim->get_pad();
    if (kernel_size[0] == kernel_size[1]) {
      avg_pool_param->set_kernel_size(kernel_size[0]);
    } else {
      avg_pool_param->set_kernel_h(kernel_size[0]);
      avg_pool_param->set_kernel_w(kernel_size[1]);
    }
    if (stride[0] == stride[1]) {
      avg_pool_param->set_stride(stride[0]);
    } else {
      avg_pool_param->set_stride_h(stride[0]);
      avg_pool_param->set_stride_w(stride[1]);
    }
    if (pad[0] == pad[1]) {
      avg_pool_param->set_pad(pad[0]);
    } else {
      avg_pool_param->set_pad_h(pad[0]);
      avg_pool_param->set_pad_w(pad[1]);
    }
    avg_pool_param->set_pool(caffe::PoolingParameter_PoolMethod_AVE);
    avg_pool_param->set_global_pooling(avg_pool_prim->get_global());
    if (avg_pool_prim->get_round_mode() == mindspore::RoundMode::FLOOR) {
      avg_pool_param->set_round_mode(caffe::PoolingParameter_RoundMode_FLOOR);
    } else if (avg_pool_prim->get_round_mode() == mindspore::RoundMode::CEIL) {
      avg_pool_param->set_round_mode(caffe::PoolingParameter_RoundMode_CEIL);
    }
  } else {
    MS_LOG(ERROR) << "current pool method is not supported.";
    return RET_ERROR;
  }

  return lite::RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeMaxPoolingDeparser("MaxPoolFusion",
                                                     new CaffePoolingDeparser(caffe::PoolingParameter::MAX));
CaffeNodeDeparserRegistrar g_caffeAvgPoolingDeparser("AvgPoolFusion",
                                                     new CaffePoolingDeparser(caffe::PoolingParameter::AVE));
}  // namespace lite
}  // namespace mindspore
