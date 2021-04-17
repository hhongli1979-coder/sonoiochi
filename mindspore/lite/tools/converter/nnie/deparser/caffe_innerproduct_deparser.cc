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

#include "tools/converter/nnie/deparser/caffe_innerproduct_deparser.h"
#include <memory>
#include <vector>
#include <string>
#include "src/param_value_lite.h"
#include "tools/converter/nnie/utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/fusion/full_connection.h"

namespace mindspore {
namespace lite {
namespace {
constexpr size_t kWeightIndex = 2;
}  // namespace
STATUS CaffeInnerProductDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param,
                                          const PrimitivePtr &prim) {
  auto fc_prim = utils::cast<std::shared_ptr<mindspore::ops::FullConnection>>(prim);
  MS_ASSERT(fc_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("InnerProduct");

  if (SetBottomTopLayer(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto fc_param = layer_param->mutable_inner_product_param();
  ShapeVector shape_vector;
  MS_ASSERT(cnode->input(kWeightIndex) != nullptr);
  auto status = GetShapeVectorFromParameter(cnode->input(kWeightIndex), &shape_vector);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "get node shape failed";
    return false;
  }
  if (!shape_vector.empty()) {
    fc_param->set_num_output(shape_vector.front());
  }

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

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeInnerProductDeparser("FullConnection", new CaffeInnerProductDeparser());
}  // namespace lite
}  // namespace mindspore
