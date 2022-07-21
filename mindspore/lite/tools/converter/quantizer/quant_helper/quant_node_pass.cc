/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/converter/quantizer/quant_helper/quant_node_pass.h"
#include "include/errorcode.h"
#include "tools/converter/quantizer/quantize_util.h"

namespace mindspore::lite::quant {
int QuantNodePass::quant() {
  CHECK_NULL_RETURN(func_graph_);
  auto cnodes = func_graph_->GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    auto holder = GetCNodeQuantHolder(cnode);
    auto quant_type = holder->quant_type();
    auto node_name = cnode->fullname_with_scope();
    if (quant_type == schema::QuantType_QUANT_NONE) {
      // Remove unused quant param.
      MS_LOG(INFO) << node_name << " is not quant node.";
    } else if (quant_type == schema::QuantType_QUANT_WEIGHT) {
      // Reference Weight Quant
      MS_LOG(INFO) << node_name << " is weight quant node.";
    } else if (quant_type == schema::QuantType_QUANT_ALL) {
      // Quant Activation to Int8.
      // Quant Weight to Int8.
      // Update Bias Quant Param. (bias_scale = a_scale * b_scale)
      // Quant Bias to Int32.
      MS_LOG(INFO) << node_name << " is full quant node.";
    } else {
      MS_LOG(ERROR) << node_name << " is not support quant type:" << quant_type;
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace mindspore::lite::quant
