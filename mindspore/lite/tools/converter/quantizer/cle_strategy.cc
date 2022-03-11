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

#include "tools/converter/quantizer/cle_strategy.h"
#include <memory>
#include <vector>
#include "tools/converter/quantizer/cle_pattern.h"
#include "include/errorcode.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/fusion/conv2d_fusion.h"

namespace mindspore::lite::quant {
using lite::RET_ERROR;
using lite::RET_OK;
int CLEStrategy::ReplaceRelu6ToRelu() {
  // Optimize with pattern.
  auto cnodes = func_graph_->GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    if (opt::CheckPrimitiveType(cnode, prim::kPrimConv2DFusion)) {
      auto primitive = GetValueNode<PrimitivePtr>(cnode->input(0));
      auto name = cnode->fullname_with_scope();
      auto conv2d = primitive->cast<std::shared_ptr<ops::Conv2DFusion>>();
      if (conv2d->HasAttr(ops::kActivationType) && conv2d->get_activation_type() == RELU6) {
        MS_LOG(INFO) << name << " replace relu6 to relu.";
        conv2d->set_activation_type(RELU);
      }
    }
  }
  return RET_OK;
}

int CLEStrategy::Run() {
  auto ret = ReplaceRelu6ToRelu();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Replace Relu6 to Relu failed.";
    return ret;
  }
  ret = FindPatten();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Find patten failed.";
    return ret;
  }
  return RET_OK;
}

int CLEStrategy::FindPatten() {
  std::unique_ptr<opt::Pass> pattern = std::make_unique<CLEPattern>();
  pattern->Run(func_graph_);
  return RET_OK;
}
}  // namespace mindspore::lite::quant
