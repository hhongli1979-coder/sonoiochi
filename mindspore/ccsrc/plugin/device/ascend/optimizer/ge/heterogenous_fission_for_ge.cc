/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/optimizer/ge/heterogenous_fission_for_ge.h"
#include <vector>
#include <memory>
#include "include/common/utils/anfalgo.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace opt {
namespace {
constexpr char kIndexAttrName[] = "index";
constexpr char kQueueNameAttrName[] = "queue_name";
constexpr char kSharedNameAttrName[] = "shared_name";
constexpr char kOutputTypesAttrName[] = "output_types";
constexpr char kTypesAttrName[] = "types";
constexpr char kOutputShapesAttrName[] = "output_shapes";
constexpr char kShapesAttrName[] = "shapes";
}  // namespace

const BaseRef HeterogenousFissionForGE::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimGetNext, Xs});
}

// Set the attr dtype and convert it to ge_dtype
const AnfNodePtr HeterogenousFissionForGE::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                   const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  if (!ms_context->get_param<bool>(MS_CTX_ENABLE_GE_HETEROGENOUS)) {
    return nullptr;
  }

  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  // create QueueData node
  auto queue_data_node = graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kQueueDataOpName))});
  MS_EXCEPTION_IF_NULL(queue_data_node);
  int64_t index = 0;
  common::AnfAlgo::SetNodeAttr(kIndexAttrName, MakeValue(index), queue_data_node);
  common::AnfAlgo::CopyNodeAttr(kSharedNameAttrName, kQueueNameAttrName, cnode, queue_data_node);
  common::AnfAlgo::CopyNodeAttr(kTypesAttrName, kOutputTypesAttrName, cnode, queue_data_node);
  common::AnfAlgo::CopyNodeAttr(kShapesAttrName, kOutputShapesAttrName, cnode, queue_data_node);
  std::vector<int64_t> queue_data_shape = {1};
  auto queue_data_abstract = std::make_shared<abstract::AbstractTensor>(kUInt8, queue_data_shape);
  queue_data_node->set_abstract(queue_data_abstract);

  // Create GetNextFromQueue node
  auto getnext_from_queue_node =
    graph->NewCNode({NewValueNode(std::make_shared<Primitive>(kGetNextFromQueueOpName)), queue_data_node});
  MS_EXCEPTION_IF_NULL(getnext_from_queue_node);
  common::AnfAlgo::CopyNodeAttr(kTypesAttrName, kOutputTypesAttrName, cnode, getnext_from_queue_node);
  common::AnfAlgo::CopyNodeAttr(kShapesAttrName, kOutputShapesAttrName, cnode, getnext_from_queue_node);
  getnext_from_queue_node->set_abstract(cnode->abstract());

  return getnext_from_queue_node;
}
}  // namespace opt
}  // namespace mindspore
