/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include <queue>
#include <algorithm>
#include <cassert>
#include <cfloat>

#include "converter/optimizer/graph/onnx_unquant_node_quant_param_fill_pass.h"
#include "utils/log_adapter.h"
#include "converter/common/tensor_util.h"

namespace mindspore {
namespace predict {
STATUS OnnxUnQuantNodeQuantParamFillPass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto &node : subGraph->nodes) {
      MS_ASSERT(node != nullptr);
      if (node->attr.type != OpT_DeConv2D && node->attr.type != OpT_DeDepthwiseConv2D) {
        continue;
      }
      bool hasBias;
      if (node->attr.type == OpT_DeConv2D) {
        MS_ASSERT(node->attr.AsDeConv2D() != nullptr);
        hasBias = node->attr.AsDeConv2D()->hasBias;
      } else {
        MS_ASSERT(node->attr.AsDeDepthwiseConv2D() != nullptr);
        hasBias = node->attr.AsDeDepthwiseConv2D()->hasBias;
      }
      size_t requiredQuantParamsNum = hasBias ? 4 : 3;
      if (node->quantParam.size() == requiredQuantParamsNum) {
        continue;
      }
      MS_ASSERT(node->quantParam.size() == 2);

      auto defaultquantParamArray = std::unique_ptr<QuantParamArrayT>(new (std::nothrow) QuantParamArrayT());
      if (defaultquantParamArray == nullptr) {
        MS_LOGE("new defaultquantParamArray failed");
        return RET_ERROR;
      }
      auto defaultQuantParam = std::unique_ptr<QuantParamT>(new (std::nothrow) QuantParamT());
      if (defaultQuantParam == nullptr) {
        MS_LOGE("new defaultQuantParam failed");
        return RET_ERROR;
      }
      defaultQuantParam->scale = FLT_MAX;
      defaultQuantParam->zeroPoint = 0;
      defaultQuantParam->min = FLT_MAX;
      defaultQuantParam->max = FLT_MAX;
      defaultQuantParam->narrowRange = true;
      defaultQuantParam->numBits = -1;
      defaultquantParamArray->param.emplace_back(std::move(defaultQuantParam));

      if (hasBias) {
        auto defaultquantParamArrayCopy = CopyQuantParamArrayT(defaultquantParamArray);
        if (defaultquantParamArrayCopy == nullptr) {
          MS_LOGE("CopyQuantParamArray return nullptr");
          return RET_ERROR;
        }
        node->quantParam.insert(node->quantParam.begin() + 1, std::move(defaultquantParamArrayCopy));
      }
      node->quantParam.insert(node->quantParam.begin() + 1, std::move(defaultquantParamArray));
    }
    return RET_OK;
  }
}
}  // namespace predict
}  // namespace mindspore
