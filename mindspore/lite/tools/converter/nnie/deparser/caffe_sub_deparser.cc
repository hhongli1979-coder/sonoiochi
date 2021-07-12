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

#include "deparser/caffe_sub_deparser.h"
#include <memory>
#include <string>
#include "ops/sub.h"
#include "ops/bias_add.h"

namespace mindspore {
namespace lite {
STATUS CaffeSubDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                 const CNodePtrList &output_cnodes) {
  auto input_node = cnode->input(1);
  MS_ASSERT(input_node != nullptr);
  auto input_anode = cnode->input(2);
  MS_ASSERT(input_anode != nullptr);
  if (utils::isa<ParameterPtr>(input_anode)) {
    auto bias_prim = utils::cast<std::shared_ptr<mindspore::ops::BiasAdd>>(prim);
    MS_ASSERT(bias_prim != nullptr);

    auto layer_param = net_param->add_layer();
    layer_param->set_name(cnode->fullname_with_scope());
    layer_param->set_type("Bias");

    if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
      MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
      return RET_ERROR;
    }

    auto bias_param = layer_param->mutable_bias_param();
    bias_param->set_axis(1);
    bias_param->set_num_axes(1);
    if (SubDeparserAddBlob(cnode, layer_param) != RET_OK) {
      MS_LOG(ERROR) << "add blob failed.";
      return RET_ERROR;
    }
  } else {
    auto layer_param = net_param->add_layer();
    layer_param->set_name(cnode->fullname_with_scope());
    layer_param->set_type("Eltwise");

    if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
      MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
      return RET_ERROR;
    }

    auto sub_param = layer_param->mutable_eltwise_param();
    sub_param->set_operation(caffe::EltwiseParameter_EltwiseOp_SUM);
    sub_param->add_coeff(1);
    sub_param->add_coeff(-1);
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeSubDeparser("SubFusion", new CaffeSubDeparser());
}  // namespace lite
}  // namespace mindspore
