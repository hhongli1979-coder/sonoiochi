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

#include "deparser/caffe_slice_deparser.h"
#include <memory>
#include <vector>
#include <string>
#include "ops/split.h"

namespace mindspore {
namespace lite {
STATUS CaffeSliceDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                   const CNodePtrList &output_cnodes) {
  auto slice_prim = utils::cast<std::shared_ptr<mindspore::ops::Split>>(prim);
  MS_ASSERT(slice_prim != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Slice");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto slice_param = layer_param->mutable_slice_param();
  if (slice_prim->GetAttr("axis") != nullptr) {
    slice_param->set_axis(static_cast<int32_t>(slice_prim->get_axis()));
  }

  if (slice_prim->GetAttr("size_splits") != nullptr) {
    auto slice_points = GetValue<std::vector<int64_t>>(slice_prim->GetAttr("size_splits"));
    for (size_t i = 0; i < slice_points.size() - 1; i++) {
      if (i == 0) {
        slice_param->add_slice_point(slice_points[i]);
      } else {
        slice_param->add_slice_point(slice_points[i - 1] + slice_points[i]);
      }
    }
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeSliceDeparser("Split", new CaffeSliceDeparser());
}  // namespace lite
}  // namespace mindspore
