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

#include "converter/optimizer/graph/onnx_bn_node_output_reduce_pass.h"
#include "utils/log_adapter.h"
#include "converter/common/converter_op_utils.h"
#include "converter/common/graph_util.h"

namespace mindspore {
namespace predict {
STATUS OnnxBNNodeOutputReducePass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      if (OpT_FusedBatchNorm != GetOpType(*(iter->get()))) {
        continue;
      }
      auto &bnNode = *iter;
      MS_ASSERT(bnNode != nullptr);
      auto outputIndexes = bnNode->outputIndex;
      outputIndexes.erase(outputIndexes.begin());
      auto status = RemoveTensor(subGraph.get(), outputIndexes);
      if (status != RET_OK) {
        MS_LOGE("RemoveTensor failed: %d, node: %s", status, bnNode->name.c_str());
        return status;
      }
    }
  }
  return RET_OK;
}
}  // namespace predict
}  // namespace mindspore
