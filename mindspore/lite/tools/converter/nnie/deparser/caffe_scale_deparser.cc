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

#include "tools/converter/nnie/deparser/caffe_scale_deparser.h"
#include <memory>
#include <string>
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/scale.h"

namespace mindspore {
namespace lite {
STATUS CaffeScaleDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim) {
  auto scale_prim = utils::cast<std::shared_ptr<mindspore::ops::Scale>>(prim);
  MS_ASSERT(scale_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Scale");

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
  auto scale_param = layer_param->mutable_scale_param();
  scale_param->set_axis(static_cast<int32_t>(scale_prim->get_axis()));

  // write blobs
  for (size_t i = 1; i < cnode->inputs().size(); i++) {
    AnfNodePtr input_node = cnode->input(i);
    if (utils::isa<CNode>(input_node)) {
      MS_LOG(INFO) << "cnode don't have blobs";
      continue;
    }
    if (utils::isa<ParameterPtr>(input_node)) {
      auto input_param_node = input_node->cast<ParameterPtr>();
      if (!input_param_node->has_default()) {
        MS_LOG(INFO) << "graph input don't have blobs";
        continue;
      }
      auto blob = layer_param->add_blobs();
      auto blob_shape = blob->mutable_shape();
      auto param_value = std::dynamic_pointer_cast<ParamValueLite>(input_param_node->default_param());
      if (param_value != nullptr && param_value->tensor_size() != 0) {
        auto raw_datas = static_cast<float *>(param_value->tensor_addr());
        auto elem_count = param_value->tensor_shape_size();
        auto dims = param_value->tensor_shape();
        for (int j = 0; j < elem_count; j++) {
          blob->add_data(raw_datas[j]);
        }
        for (auto &d : dims) {
          blob_shape->add_dim(d);
        }
      }
    }
  }

  return lite::RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeScaleDeparser("ScaleFusion", new CaffeScaleDeparser());
}  // namespace lite
}  // namespace mindspore
