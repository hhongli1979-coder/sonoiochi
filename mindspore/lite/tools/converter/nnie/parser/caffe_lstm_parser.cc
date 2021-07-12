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

#include "parser/caffe_lstm_parser.h"
#include <memory>
#include <vector>
#include "ops/custom.h"

namespace mindspore {
namespace lite {
namespace {
void ModifyBlobShape(caffe::LayerParameter *mutable_weight, const std::unique_ptr<ops::Custom> &prim) {
  std::vector<bool> shape_changed(mutable_weight->mutable_blobs()->size(), false);
  for (int i = 0; i < mutable_weight->mutable_blobs()->size(); i++) {
    auto blob = mutable_weight->mutable_blobs(i);
    int blob_size = blob->data_size();
    auto shape = blob->mutable_shape();
    auto shape_size = std::accumulate(shape->dim().begin(), shape->dim().end(), 1, std::multiplies<int>());
    if (blob_size == shape_size * 4) {
      shape_changed[i] = true;
      shape->set_dim(0, shape->dim(0) * 4);
    }
  }
  prim->AddAttr("shape_changed", MakeValue<std::vector<bool>>(shape_changed));
}
}  // namespace
ops::PrimitiveC *CaffeLSTMParser::Parse(const caffe::LayerParameter &proto, const caffe::LayerParameter &weight) {
  auto prim = std::make_unique<ops::Custom>();
  prim->set_type("LSTM");

  if (proto.has_recurrent_param()) {
    const auto &lstm_param = proto.recurrent_param();
    if (lstm_param.has_num_output()) {
      prim->AddAttr("num_output", MakeValue<uint32_t>(lstm_param.num_output()));
    }
  }

  // modify blob shape when blob shape is not matched with blob data size
  auto mutable_weight = const_cast<caffe::LayerParameter *>(&weight);
  (void)ModifyBlobShape(mutable_weight, prim);

  return prim.release();
}

CaffeNodeRegistrar g_caffeLSTMParser("LSTM", new CaffeLSTMParser());
}  // namespace lite
}  // namespace mindspore
