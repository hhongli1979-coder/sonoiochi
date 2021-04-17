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

#include "tools/converter/nnie/deparser/caffe_eltwise_deparser.h"
#include <memory>
#include <string>
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/eltwise.h"

namespace mindspore {
namespace lite {
STATUS CaffeEltwiseDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim) {
  auto eltwise_prim = utils::cast<std::shared_ptr<mindspore::ops::Eltwise>>(prim);
  MS_ASSERT(eltwise_prim != nullptr);

  auto input_anode = cnode->input(1);
  MS_ASSERT(input_anode != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("Eltwise");

  if (SetBottomTopLayer(cnode, layer_param) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto eltwise_param = layer_param->mutable_eltwise_param();
  EltwiseMode eltwise_mode = eltwise_prim->get_mode();
  switch (eltwise_mode) {
    case mindspore::EltwiseMode::PROD:
      eltwise_param->set_operation(caffe::EltwiseParameter_EltwiseOp_PROD);
      break;
    case mindspore::EltwiseMode::SUM:
      eltwise_param->set_operation(caffe::EltwiseParameter_EltwiseOp_SUM);
      break;
    case mindspore::EltwiseMode::MAXIMUM:
      eltwise_param->set_operation(caffe::EltwiseParameter_EltwiseOp_MAX);
      break;
    default:
      MS_LOG(ERROR) << "Eltwise parse params fail, unsupported operation: " << eltwise_mode;
      return RET_ERROR;
  }

  return lite::RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeEltwiseDeparser("Eltwise", new CaffeEltwiseDeparser());
}  // namespace lite
}  // namespace mindspore
