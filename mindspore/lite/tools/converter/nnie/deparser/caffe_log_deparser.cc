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

#include "tools/converter/nnie/deparser/caffe_log_deparser.h"
#include <vector>
#include <string>
#include <memory>
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/op_utils.h"
#include "ops/log.h"

namespace mindspore {
namespace lite {
STATUS CaffeLogDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim) {
  auto log_prim = utils::cast<std::shared_ptr<mindspore::ops::Log>>(prim);
  MS_ASSERT(log_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Log");

  if (SetBottomTopLayer(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  return lite::RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeLogDeparser("Log", new CaffeLogDeparser());
}  // namespace lite
}  // namespace mindspore
