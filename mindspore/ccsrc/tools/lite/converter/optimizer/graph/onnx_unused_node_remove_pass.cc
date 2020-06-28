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
#include "converter/optimizer/graph/onnx_unused_node_remove_pass.h"
#include "utils/log_adapter.h"
#include "converter/common/graph_util.h"
#include "converter/common/converter_op_utils.h"
#include "converter/common/tensor_util.h"
#include "converter/common/node_util.h"
#include "include/errorcode.h"
#include "schema/inner/ms_generated.h"
#include "converter/quantizer/quantize_util.h"
#include "onnx_unused_node_remove_pass.h"

namespace mindspore {
namespace predict {
STATUS OnnxUnusedNodeRemovePass::Run(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  auto status = DeQuantNodeRemove(graph);
  if (status != RET_OK) {
    MS_LOGE("DeQuantNodeRemove failed: %d", status);
    return RET_ERROR;
  }
  status = QuantNodeRemove(graph);
  if (status != RET_OK) {
    MS_LOGE("DeQuantNodeRemove failed: %d", status);
    return RET_ERROR;
  }
  status = TransposeNodeRemove(graph);
  if (status != RET_OK) {
    MS_LOGE("DeQuantNodeRemove failed: %d", status);
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS OnnxUnusedNodeRemovePass::DeQuantNodeRemove(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      if (OpT_OnnxInt8Dequantize == GetOpType(*(iter->get()))) {
        auto status = IsolateOneWayNode(subGraph.get(), iter->get());
        if (status != RET_OK) {
          MS_LOGE("IsolateOneWayNode %s failed: %d", iter->get()->name.c_str(), status);
          return status;
        }
      }
    }
  }
  return RET_OK;
}

STATUS OnnxUnusedNodeRemovePass::QuantNodeRemove(GraphDefT *graph) {
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      if (OpT_OnnxInt8Quantize != GetOpType(*(iter->get()))) {
        continue;
      }
      MS_ASSERT(*iter != nullptr);

      if ((*iter)->quantParam.size() == 1) {  // onnx graph input node(Int8Quantize) will only has one quantParam
        MS_ASSERT((*iter)->quantParam.front() != nullptr);
        auto quantParamArrayCopy = CopyQuantParamArrayT((*iter)->quantParam.front());
        if (quantParamArrayCopy == nullptr) {
          MS_LOGE("CopyQuantParamArray return nullptr");
          return RET_ERROR;
        }
        (*iter)->quantParam.emplace_back(std::move(quantParamArrayCopy));
      }

      auto status = BroadCastQuantParam(subGraph, *iter);
      if (status != RET_OK) {
        MS_LOGE("BroadCastQuantParam %s failed: %d", iter->get()->name.c_str(), status);
        return status;
      }

      status = IsolateOneWayNode(subGraph.get(), iter->get());
      if (status != RET_OK) {
        MS_LOGE("IsolateOneWayNode %s failed: %d", iter->get()->name.c_str(), status);
        return status;
      }
    }
  }
  return RET_OK;
}

STATUS OnnxUnusedNodeRemovePass::TransposeNodeRemove(GraphDefT *graph) {
  std::vector<int> nc2nhPerm = {0, 2, 3, 1};
  std::vector<int> nh2ncPerm = {0, 3, 1, 2};
  MS_ASSERT(graph != nullptr);
  for (auto &subGraph : graph->subgraphs) {
    MS_ASSERT(subGraph != nullptr);
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      if (OpT_Transpose != GetOpType(*(iter->get()))) {
        continue;
      }
      auto &node = **iter;
      MS_ASSERT(node.attr.AsTranspose() != nullptr);
      auto oriPerm = node.attr.AsTranspose()->perm;
      if (oriPerm.size() != 4) {
        continue;
      }
      std::vector<int> perm(4);
      std::transform(oriPerm.begin(), oriPerm.end(), perm.begin(), [](const int32_t i) { return i; });
      if (perm != nc2nhPerm && perm != nh2ncPerm) {
        continue;
      }

      // transpose whose links to conv and whose perm is (0231) is suit to remove
      // transpose whose links from conv and whose perm is (0312) is suit to remove
      bool suitToRemove = false;
      auto preNodeIdexes = GetInputNodeIdx(*(subGraph), **iter);
      for (auto preNodeIdx : preNodeIdexes) {
        MS_ASSERT(subGraph->nodes.size() > preNodeIdx);
        auto &preNode = subGraph->nodes.at(preNodeIdx);
        MS_ASSERT(preNode != nullptr);
        if (OpT_Conv2D == GetOpType(*(preNode.get())) || OpT_DepthwiseConv2D == GetOpType(*(preNode.get()))) {
          if (perm == nh2ncPerm) {
            suitToRemove = true;
            break;
          }
        }
      }

      if (!suitToRemove) {
        auto postNodeIdxes = GetOutputNodeIdx(*subGraph, **iter);
        for (auto postNodeIdx : postNodeIdxes) {
          MS_ASSERT(subGraph->nodes.size() > postNodeIdx);
          auto &postNode = subGraph->nodes.at(postNodeIdx);
          MS_ASSERT(postNode != nullptr);
          if (OpT_Conv2D == GetOpType(*(postNode.get())) || OpT_DepthwiseConv2D == GetOpType(*(postNode.get()))) {
            if (perm == nc2nhPerm) {
              suitToRemove = true;
              break;
            }
          }
        }
      }

      if (!suitToRemove) {
        continue;
      }

      auto status = BroadCastQuantParam(subGraph, *iter);
      if (status != RET_OK) {
        MS_LOGE("BroadCastQuantParam %s failed: %d", iter->get()->name.c_str(), status);
        return status;
      }

      status = IsolateOneWayNode(subGraph.get(), iter->get());
      if (status != RET_OK) {
        MS_LOGE("IsolateOneWayNode %s failed: %d", iter->get()->name.c_str(), status);
        return status;
      }
    }
  }
  return RET_OK;
}
}  // namespace predict
}  // namespace mindspore
