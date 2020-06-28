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

#include "common/utils.h"
#include "converter/optimizer/graph/onnx_unused_quant_param_remove_pass.h"
#include "utils/log_adapter.h"
#include "converter/common/graph_util.h"
#include "converter/common/converter_op_utils.h"
#include "converter/common/tensor_util.h"
#include "converter/common/node_util.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"
#include "converter/quantizer/quantize_util.h"

namespace mindspore {
namespace predict {
STATUS OnnxUnusedQuantParamRemovePass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto &node : subGraph->nodes) {
        if (!node->quantParam.empty()) {
        for (auto &quantParam : node->quantParam) {
          if (quantParam != nullptr) {
            (void)quantParam.release();
          }
        }
        node->quantParam.clear();
      }
    }
  }
  return RET_OK;
}
}  // namespace predict
}  // namespace mindspore
