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

#include "deparser/caffe_activation_deparser.h"
#include <memory>
#include <string>
#include "ops/fusion/activation.h"

namespace mindspore {
namespace lite {
STATUS CaffeActivationDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                        const CNodePtrList &output_cnodes) {
  auto activation_prim = utils::cast<std::shared_ptr<mindspore::ops::Activation>>(prim);
  MS_ASSERT(activation_prim != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto activation_type = activation_prim->get_activation_type();
  switch (activation_type) {
    case mindspore::RELU: {
      layer_param->set_type("ReLU");
      break;
    }
    case mindspore::TANH: {
      layer_param->set_type("TanH");
      break;
    }
    case mindspore::SIGMOID: {
      layer_param->set_type("Sigmoid");
      break;
    }
    case mindspore::LEAKY_RELU: {
      layer_param->set_type("ReLU");
      auto relu_param = layer_param->mutable_relu_param();
      relu_param->set_negative_slope(static_cast<float>(activation_prim->get_alpha()));
      break;
    }
    default:
      MS_LOG(ERROR) << "current activation not supported. " << activation_type;
      break;
  }
  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeActivationDeparser("Activation", new CaffeActivationDeparser());
}  // namespace lite
}  // namespace mindspore
