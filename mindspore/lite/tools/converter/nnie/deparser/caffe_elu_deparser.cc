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

#include "deparser/caffe_elu_deparser.h"
#include <math.h>
#include <memory>
#include <string>
#include "ops/elu.h"

namespace mindspore {
namespace lite {
STATUS CaffeEluDeparser::deparse(const CNodePtr &cnode, caffe::NetParameter *net_param, const PrimitivePtr &prim,
                                 const CNodePtrList &output_cnodes) {
  auto elu_prim = utils::cast<std::shared_ptr<mindspore::ops::Elu>>(prim);
  MS_ASSERT(elu_prim != nullptr);
  auto layer_param = net_param->add_layer();
  layer_param->set_name(cnode->fullname_with_scope());
  layer_param->set_type("ELU");

  if (SetBottomTopLayer(cnode, layer_param, output_cnodes) != RET_OK) {
    MS_LOG(ERROR) << "set caffe node bottom top layer failed.";
    return RET_ERROR;
  }

  auto elu_param = layer_param->mutable_elu_param();
  if (fabs(elu_prim->get_alpha()) > 1e-6) {
    elu_param->set_alpha(elu_prim->get_alpha());
  }

  return RET_OK;
}

CaffeNodeDeparserRegistrar g_caffeEluDeparser("Elu", new CaffeEluDeparser());
}  // namespace lite
}  // namespace mindspore
