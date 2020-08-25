/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "backend/optimizer/ascend/ir_fission/gatherV2_fission.h"
#include <memory>
#include <vector>
#include "backend/session/anf_runtime_algorithm.h"
#include "ir/primitive.h"
#include "utils/utils.h"

namespace mindspore {
namespace opt {
namespace {
CNodePtr CreatePadding(const FuncGraphPtr &graph, const CNodePtr &origin_node, const size_t &pad_dim_size) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(origin_node);
  std::vector<AnfNodePtr> padding_inputs = {NewValueNode(std::make_shared<Primitive>(kPaddingOpName)),
                                            origin_node->input(1)};
  auto padding = graph->NewCNode(padding_inputs);
  MS_EXCEPTION_IF_NULL(padding);
  padding->set_scope(origin_node->scope());
  auto shape = AnfAlgo::GetPrevNodeOutputInferShape(origin_node, 0);
  shape[shape.size() - 1] = pad_dim_size;
  AnfAlgo::SetOutputInferTypeAndShape({AnfAlgo::GetPrevNodeOutputInferDataType(origin_node, 0)}, {shape},
                                      padding.get());
  AnfAlgo::SetNodeAttr(kAttrPadDimSize, MakeValue(SizeToInt(pad_dim_size)), padding);
  return padding;
}

CNodePtr CreateGatherV2(const FuncGraphPtr &graph, const CNodePtr &origin_node, const CNodePtr &padding,
                        const size_t &pad_dim_size) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(origin_node);
  MS_EXCEPTION_IF_NULL(padding);
  std::vector<AnfNodePtr> gather8_inputs = {NewValueNode(std::make_shared<Primitive>(prim::kPrimGatherV2->name())),
                                            padding, origin_node->input(2)};
  auto gatherV2 = graph->NewCNode(gather8_inputs);
  MS_EXCEPTION_IF_NULL(gatherV2);
  gatherV2->set_scope(origin_node->scope());
  auto shape = AnfAlgo::GetOutputInferShape(origin_node, 0);
  shape[shape.size() - 1] = pad_dim_size;
  AnfAlgo::SetOutputInferTypeAndShape({AnfAlgo::GetOutputInferDataType(origin_node, 0)}, {shape}, gatherV2.get());
  int axis = GetValue<int>(AnfAlgo::GetCNodePrimitive(origin_node)->GetAttr(kAttrAxis));
  AnfAlgo::SetNodeAttr(kAttrAxis, MakeValue(axis), gatherV2);
  return gatherV2;
}

CNodePtr CreateSlice(const FuncGraphPtr &graph, const CNodePtr &gatherV2, const CNodePtr &gather8) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(gatherV2);
  MS_EXCEPTION_IF_NULL(gather8);
  std::vector<AnfNodePtr> slice_inputs = {NewValueNode(std::make_shared<Primitive>(kSliceOpName)), gather8};
  auto slice = graph->NewCNode(slice_inputs);
  MS_EXCEPTION_IF_NULL(slice);
  slice->set_scope(gatherV2->scope());
  slice->set_abstract(gatherV2->abstract());
  auto gatherV2_shape = AnfAlgo::GetOutputInferShape(gatherV2, 0);
  std::vector<size_t> offsets(gatherV2_shape.size(), 0);
  AnfAlgo::SetNodeAttr(kAttrBegin, MakeValue(Convert2Int(offsets)), slice);
  AnfAlgo::SetNodeAttr(kAttrSize, MakeValue(Convert2Int(gatherV2_shape)), slice);
  return slice;
}
}  // namespace

const BaseRef GatherV2Fission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  VectorRef pattern({prim::kPrimGatherV2, Xs});
  return pattern;
}

const AnfNodePtr GatherV2Fission::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto origin_node = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(origin_node);
  if (origin_node->size() != kGatherV2InputNum + 1) {
    MS_LOG(INFO) << "GatherV2 has wrong inputs num, not equal " << kUnsortedSegmentSumInputNum
                 << ". CNode= " << origin_node->DebugString();
    return nullptr;
  }
  auto input0_shape = AnfAlgo::GetPrevNodeOutputInferShape(origin_node, 0);
  if (input0_shape.size() < 2) {
    MS_LOG(INFO) << "Input0's shape size less than 2, not optimize";
    return nullptr;
  }
  if (input0_shape[input0_shape.size() - 1] != 1) {
    MS_LOG(INFO) << "GatherV2 is not need fission. The last value of input0's shape is "
                 << input0_shape[input0_shape.size() - 1];
    return nullptr;
  }
  size_t pad_dim_size;
  auto input_dtype = AnfAlgo::GetPrevNodeOutputInferDataType(origin_node, 0);
  if (input_dtype == kNumberTypeFloat32) {
    pad_dim_size = 8;
  } else if (input_dtype == kNumberTypeFloat16) {
    pad_dim_size = 16;
  } else {
    MS_LOG(INFO) << "GatherV2 data type not in (float32, float16), no need change";
    return nullptr;
  }

  auto padding = CreatePadding(graph, origin_node, pad_dim_size);
  auto gather8 = CreateGatherV2(graph, origin_node, padding, pad_dim_size);
  return CreateSlice(graph, origin_node, gather8);
}
}  // namespace opt
}  // namespace mindspore
