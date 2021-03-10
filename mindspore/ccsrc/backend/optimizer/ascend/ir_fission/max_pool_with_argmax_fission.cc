/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "backend/optimizer/ascend/ir_fission/max_pool_with_argmax_fission.h"
#include <vector>
#include <memory>
#include <string>
#include <algorithm>
#include "utils/utils.h"
#include "utils/ms_context.h"
#include "backend/optimizer/common/helper.h"
#include "runtime/device/kernel_info.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "utils/trace_base.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kDim1 = 1;
constexpr size_t kDim2 = 2;
constexpr size_t kDim3 = 3;
constexpr size_t kDim4 = 4;
constexpr size_t kMaxPoolWithArgmaxAxisNum = 4;
constexpr size_t kMaskOutputIndex = 1;
constexpr size_t kBlockSize = 16;

bool GetOutputShapeForMask2Argmax(const FuncGraphPtr &graph, const AnfNodePtr &node, const AnfNodePtr &origin_input,
                                  std::vector<size_t> *origin_shape, std::vector<size_t> *mask_output_shape) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(origin_input);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto input_format = AnfAlgo::GetNodeAttr<std::string>(cnode, "format");
  auto input_shape = AnfAlgo::GetOutputInferShape(origin_input, 0);

  auto ksize = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(cnode, "kernel_size");
  auto strides = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(cnode, "strides");
  auto pad_mode = AnfAlgo::GetNodeAttr<std::string>(cnode, "pad_mode");
  if ((ksize.size() != kMaxPoolWithArgmaxAxisNum) || (strides.size() != kMaxPoolWithArgmaxAxisNum)) {
    MS_LOG(INFO) << "Length of ksize and strides must be equal to the length of shape.";
    return false;
  }
  if (pad_mode != "VALID" && pad_mode != "SAME") {
    MS_LOG(INFO) << "MaxPoolWithArgmax can only support SAME or VALID padding mode.";
    return false;
  }
  if (input_format == kOpFormat_NHWC) {
    *origin_shape = input_shape;
  } else {
    *origin_shape = {input_shape[0], input_shape[2], input_shape[3], input_shape[1]};
  }

  // set output max shape
  std::vector<int64_t> output_shape;
  if (input_format == kOpFormat_NHWC) {
    for (size_t i = 0; i < input_shape.size(); i++) {
      int64_t dims;
      if ((i == kDim1) || (i == kDim2)) {
        if (pad_mode == "SAME") {
          dims = (input_shape[i] + strides[i] - 1) / strides[i];
        } else {
          dims = (input_shape[i] - ksize[i] + 1 + (strides[i] - 1)) / strides[i];
        }
      } else {
        dims = input_shape[i];
      }
      output_shape.push_back(dims);
    }
  } else {
    for (size_t i = 0; i < input_shape.size(); i++) {
      int64_t dims;
      if ((i == kDim2) || (i == kDim3)) {
        if (pad_mode == "SAME") {
          dims = (input_shape[i] + strides[i - 1] - 1) / strides[i - 1];
        } else {
          dims = (input_shape[i] - ksize[i - 1] + 1 + (strides[i - 1] - 1)) / strides[i - 1];
        }
      } else {
        dims = input_shape[i];
      }
      output_shape.push_back(dims);
    }
  }

  (void)std::transform(output_shape.begin(), output_shape.end(), std::back_inserter(*mask_output_shape), LongToSize);
  return true;
}

bool IsNextGradOp(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  if (manager->node_users().find(node) == manager->node_users().end()) {
    return true;
  }
  for (const auto &node_index : manager->node_users()[node]) {
    const AnfNodePtr &tuple_get_item = node_index.first;
    if (!tuple_get_item->isa<CNode>() || !IsPrimitiveCNode(tuple_get_item, prim::kPrimTupleGetItem)) {
      continue;
    }
    auto tuple_get_iterm_cnode = tuple_get_item->cast<CNodePtr>();
    MS_EXCEPTION_IF_NULL(tuple_get_iterm_cnode);
    auto index_node = tuple_get_iterm_cnode->input(kInputNodeOutputIndexInTupleGetItem);
    MS_EXCEPTION_IF_NULL(index_node);
    auto value_node = index_node->cast<ValueNodePtr>();
    MS_EXCEPTION_IF_NULL(value_node);
    auto index = GetValue<int64_t>(value_node->value());
    if (index == kMaskOutputIndex) {
      if (manager->node_users().find(tuple_get_item) == manager->node_users().end()) {
        return true;
      }
      for (const auto &next_index : manager->node_users()[tuple_get_item]) {
        const AnfNodePtr &next_op = next_index.first;
        if (IsPrimitiveCNode(next_op, prim::kPrimMaxPoolGradWithArgmax) ||
            IsPrimitiveCNode(next_op, prim::kPrimMaxPoolGradGradWithArgmax)) {
          return true;
        }
      }
    }
  }
  return false;
}

AnfNodePtr CreateMask2ArgmaxNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  // input1: MaxPoolWithArgmax input
  // input2: MaxPoolWithArgmax outputs[1]
  auto origin_input = cnode->inputs()[1];
  std::vector<AnfNodePtr> ori_outputs;
  CreateMultipleOutputsOfAnfNode(func_graph, node, MaxPoolWithArgmaxOutputNum, &ori_outputs);
  std::vector<AnfNodePtr> mask2_argmax_inputs = {
    NewValueNode(std::make_shared<Primitive>(prim::kPrimMask2Argmax->name())), origin_input, ori_outputs[1]};
  auto mask2_argmax_node = func_graph->NewCNode(mask2_argmax_inputs);
  MS_EXCEPTION_IF_NULL(mask2_argmax_node);

  std::vector<size_t> oringin_shape;
  std::vector<size_t> mask_output_shape;
  bool is_get_outputs =
    GetOutputShapeForMask2Argmax(func_graph, node, origin_input, &oringin_shape, &mask_output_shape);
  if (!is_get_outputs) {
    return nullptr;
  }
  AnfAlgo::SetOutputInferTypeAndShape({kNumberTypeFloat32}, {mask_output_shape}, mask2_argmax_node.get());
  AnfAlgo::CopyNodeAttrs(node, mask2_argmax_node);
  AnfAlgo::SetNodeAttr("originshape", MakeValue(opt::Convert2Long(oringin_shape)), mask2_argmax_node);

  // cast data type of second output to UInt16.
  auto cast_node =
    func_graph->NewCNode({NewValueNode(std::make_shared<Primitive>(prim::kPrimCast->name())), mask2_argmax_node});
  MS_EXCEPTION_IF_NULL(cast_node);
  AnfAlgo::SetOutputInferTypeAndShape({kNumberTypeUInt16}, {mask_output_shape}, cast_node.get());
  AnfAlgo::SetNodeAttr(kIsBackendCast, MakeValue(true), cast_node);

  std::vector<AnfNodePtr> new_output = {NewValueNode(prim::kPrimMakeTuple), ori_outputs[0], cast_node};
  auto make_tuple = func_graph->NewCNode(new_output);
  MS_EXCEPTION_IF_NULL(make_tuple);
  AbstractBasePtrList abstract_list{ori_outputs[0]->abstract(), cast_node->abstract()};
  auto abstract_tuple = std::make_shared<abstract::AbstractTuple>(abstract_list);
  make_tuple->set_abstract(abstract_tuple);
  make_tuple->set_scope(node->scope());
  return make_tuple;
}
}  // namespace

const BaseRef MaxPoolWithArgmaxSplit::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  MS_EXCEPTION_IF_NULL(Xs);
  return VectorRef({prim::kPrimMaxPoolWithArgmax, Xs});
}

const AnfNodePtr MaxPoolWithArgmaxSplit::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                 const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  if (AnfAlgo::IsDynamicShape(node)) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (GetBoolAttr(cnode, kAttrVisited)) {
    return nullptr;
  }
  AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), node);
  if (cnode->inputs().size() != MaxPoolWithArgmaxInputNum) {
    MS_LOG(INFO) << "The node " << cnode->DebugString() << " not equal to " << MaxPoolWithArgmaxInputNum - 1
                 << " inputs";
    return nullptr;
  }
  if (IsNextGradOp(func_graph, node)) {
    MS_LOG(INFO) << "Next op of MaxPoolWithArgmax' second output is MaxPoolGradWithArgmax or MaxPoolGradGradWithArgmax,"
                 << " should not do fission.";
    return nullptr;
  }
  return CreateMask2ArgmaxNode(func_graph, node);
}
}  // namespace opt
}  // namespace mindspore
