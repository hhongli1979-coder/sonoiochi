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

#include "converter/optimizer/graph/format_trans_quant_param_fill_pass.h"
#include "utils/log_adapter.h"
#include "common/utils.h"
#include "converter/common/converter_op_utils.h"
#include "converter/common/graph_util.h"
#include "converter/common/tensor_util.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"

namespace mindspore {
namespace predict {
STATUS FormatTransNodeQuantParamFillPass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto &node : subGraph->nodes) {
      MS_ASSERT(node != nullptr);
      if (node->attr.type != OpT_Nhwc2Nchw && node->attr.type != OpT_Nchw2Nhwc) {
        continue;
      }
      // not inited
      if (!(node->quantParam.empty()) && node->quantParam.front() != nullptr &&
          !node->quantParam.front()->param.empty() && node->quantParam.front()->param.front() != nullptr &&
          node->quantParam.front()->param.front()->min != FLT_MIN) {
        continue;
      }

      auto inputIndexes = node->inputIndex;
      auto outputIndexes = node->outputIndex;
      MS_ASSERT(inputIndexes.size() == 1);
      MS_ASSERT(outputIndexes.size() == 1);
      size_t quantParamSize = inputIndexes.size() + outputIndexes.size();
      for (size_t i = 0; i < quantParamSize; i++) {
        std::unique_ptr<QuantParamT> defaultQuantParam(new (std::nothrow) QuantParamT());
        defaultQuantParam->scale = FLT_MAX;
        defaultQuantParam->zeroPoint = 0;
        defaultQuantParam->min = FLT_MAX;
        defaultQuantParam->max = FLT_MIN;
        defaultQuantParam->narrowRange = true;
        defaultQuantParam->numBits = -1;
        std::unique_ptr<QuantParamArrayT> defaultQuantParamArray(new (std::nothrow) QuantParamArrayT());
        // perchannel not support yet
        defaultQuantParamArray->param.emplace_back(std::move(defaultQuantParam));
        // perlayer
        node->quantParam.emplace_back(std::move(defaultQuantParamArray));
      }
    }
  }
  return RET_OK;
}
}  // namespace predict
}  // namespace mindspore
