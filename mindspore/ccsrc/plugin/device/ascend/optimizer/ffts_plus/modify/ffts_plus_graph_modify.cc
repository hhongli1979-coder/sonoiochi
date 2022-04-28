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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/ffts_plus_graph_modify.h"
#include "utils/hash_map.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/infer_shape.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/graph_modify/graph_modify.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"

namespace mindspore {
namespace opt {
void FFTSPlusGraphModify(const KernelGraphPtr &graph, const FFTSKnowledgeLibPtr &knowledge_lib) {
  // TODO: Get ffts valid cut plan
  HashMap<AnfNodePtr, NodeSliceInfoPtr> node_slice_info_map;

  // TODO: Real Infer Shape
  auto infer_shape = std::make_shared<InferShape>();
  infer_shape->InferShapeForFFTSStub(graph, knowledge_lib, &node_slice_info_map);

  // TODO: phonysplit/phonyconcat plan.
  auto graph_modify = std::make_shared<GraphModify>(node_slice_info_map);
  graph_modify->SliceGraphNodes(graph, knowledge_lib);
};
}  // namespace opt
}  // namespace mindspore
