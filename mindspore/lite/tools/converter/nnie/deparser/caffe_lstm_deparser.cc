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

#include "deparser/caffe_lstm_deparser.h"
#include <memory>
#include <string>
#include <vector>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
namespace {
int RestoreBlobShape(const PrimitivePtr &prim, caffe::LayerParameter *layer_param) {
  if (prim->GetAttr("shape_changed") != nullptr) {
    auto shape_changed = GetValue<std::vector<bool>>(prim->GetAttr("shape_changed"));
    for (size_t i = 0; i < shape_changed.size(); i++) {
      if (!shape_changed[i]) {
        continue;
      }
      auto blob_shape = layer_param->mutable_blobs(i)->mutable_shape();
      if (blob_shape == nullptr || blob_shape->dim(0) % 4 != 0) {
        MS_LOG(ERROR) << "blob shape is not valid, " << blob_shape->dim(0);
        return RET_ERROR;
      }
      blob_shape->set_dim(0, blob_shape->dim(0) / 4);
    }
  } else {
    MS_LOG(ERROR) << "shape_changed attr is needed.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace
STATUS CaffeLSTMDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                  const CNodePtrList &output_cnodes) {
  auto lstm_prim = utils::cast<std::shared_ptr<mindspore::ops::Custom>>(prim);
  MS_ASSERT(lstm_prim != nullptr);

  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("LSTM");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto lstm_param = layer_param->mutable_recurrent_param();
  if (lstm_prim->GetAttr("num_output") != nullptr) {
    auto num_output = GetValue<uint32_t>(lstm_prim->GetAttr("num_output"));
    lstm_param->set_num_output(num_output);
  }
  if (AddBlob(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "add blob failed.";
    return RET_ERROR;
  }

  if (RestoreBlobShape(prim, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "restore blob shape failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeLSTMDeparser("LSTM", new CaffeLSTMDeparser());
}  // namespace lite
}  // namespace mindspore
