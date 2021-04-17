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

#include "tools/converter/nnie/deparser/caffe_prelu_deparser.h"
#include <memory>
#include <string>
#include "ops/fusion/prelu_fusion.h"

namespace mindspore {
namespace lite {
STATUS CaffePReLUDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim) {
  auto prelu_prim = utils::cast<std::shared_ptr<mindspore::ops::PReLUFusion>>(prim);
  MS_ASSERT(prelu_prim != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("PReLU");

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  if (utils::isa<ParameterPtr>(input_anode)) {
    auto param_node = input_anode->cast<ParameterPtr>();
    if (param_node != nullptr && !param_node->has_default()) {  // graph input
      layer_param->add_bottom(input_anode->fullname_with_scope());
      layer_param->add_top(cnode->fullname_with_scope());
    }
  } else if (utils::isa<CNodePtr>(input_anode)) {
    auto input_cnode = input_anode->cast<CNodePtr>();
    if (input_cnode == nullptr) {
      MS_LOG(ERROR) << "input node must be cnode.";
      return RET_ERROR;
    }
    auto input_primitive = GetValueNode<PrimitivePtr>(input_cnode->input(0));
    if (input_primitive == nullptr) {
      MS_LOG(ERROR) << "primitive is nullptr:" << input_cnode->fullname_with_scope();
      return RET_ERROR;
    }
    if (input_primitive->GetAttr(kTopName) != nullptr) {
      auto input_node_name = GetValue<std::string>(input_primitive->GetAttr(kTopName));
      layer_param->add_bottom(input_node_name);
      layer_param->add_top(input_node_name);
    } else {
      layer_param->add_bottom(input_anode->fullname_with_scope());
      layer_param->add_top(cnode->fullname_with_scope());
    }
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffePReLUDeparser("PReLUFusion", new CaffePReLUDeparser());
}  // namespace lite
}  // namespace mindspore
