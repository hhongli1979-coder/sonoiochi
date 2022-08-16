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

#include "plugin/device/ascend/optimizer/ffts_plus/common/phony_node.h"
#include <string>
#include <vector>
#include <utility>
#include <memory>
#include <functional>
#include <algorithm>
#include <nlohmann/json.hpp>
#include "utils/anf_utils.h"
#include "ir/graph_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/optimizer/helper.h"
#include "backend/common/session/anf_runtime_algorithm.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"

namespace mindspore {
namespace opt {
namespace {
void GetPhonySplitOutputNode(const AnfNodePtr &node, std::vector<KernelWithIndex> *split_node_list) {
  MS_EXCEPTION_IF_NULL(node->func_graph());
  MS_EXCEPTION_IF_NULL(node->func_graph()->manager());
  auto manager = node->func_graph()->manager();
  for (const auto &user : manager->node_users()[node]) {
    if (IsPrimitiveCNode(user.first, prim::kPrimTupleGetItem) ||
        (IsPrimitiveCNode(user.first, prim::kPrimDepend) && user.second == 1)) {
      GetPhonySplitOutputNode(user.first, split_node_list);
      continue;
    }
    ThreadSliceInfo thread_slice_info;
    if (GetThreadSliceInfoFromNode(user.first, &thread_slice_info)) {
      auto input_node = user.first->cast<CNodePtr>()->input(user.second);
      auto phony_node = common::AnfAlgo::VisitKernelWithReturnType(input_node, 0);
      if (phony_node.first->isa<CNode>() &&
          IsPrimitiveCNode(phony_node.first->cast<CNodePtr>(), prim::kPrimPhonySplit)) {
        (void)split_node_list->emplace_back(std::make_pair(user.first, phony_node.second));
      }
    }
  }
}

void GetPhonySplitOutputInfo(const AnfNodePtr &node, std::vector<std::tuple<size_t, int64_t, int64_t>> *split_info) {
  std::vector<KernelWithIndex> split_node_list;
  GetPhonySplitOutputNode(node, &split_node_list);
  std::string ori_node_name;
  for (const auto &split_node : split_node_list) {
    ThreadSliceInfo thread_slice_info;
    if (GetThreadSliceInfoFromNode(split_node.first, &thread_slice_info)) {
      if (ori_node_name.empty()) {
        ori_node_name = thread_slice_info.orig_node;
      }
      if (ori_node_name != thread_slice_info.orig_node) {
        MS_LOG(EXCEPTION) << "Error split!";
        return;
      }

      // TODO(lqk): index is split node's input index, current set N dim.
      size_t index = 0;
      if (thread_slice_info.input_tensor_slices.empty() || index >= thread_slice_info.input_tensor_slices[0].size()) {
        MS_LOG(EXCEPTION) << "Error thread_slice_info!";
        return;
      }

      // current only support slice batch dim.
      const auto &input_shape = thread_slice_info.input_tensor_slices[0][index];
      std::vector<int64_t> dim_size;
      (void)std::transform(input_shape.begin(), input_shape.end(), std::back_inserter(dim_size),
                           [](const std::pair<size_t, size_t> &input) {
                             return static_cast<int64_t>(input.second) - static_cast<int64_t>(input.first);
                           });
      int64_t output_size = std::accumulate(dim_size.begin() + 1, dim_size.end(), 1, std::multiplies<int64_t>());
      int64_t offset = output_size * input_shape[0].first;
      output_size = output_size * dim_size[0];
      split_info->emplace_back(std::make_tuple(split_node.second, output_size, offset));
    }
  }
}

void SetAbstractAndScopeForPhonySplit(const AnfNodePtr &orig_node, size_t input_idx, const AnfNodePtr &phony_split,
                                      const TensorSliceInfoPtr &tensor_slice_info, size_t slice_num) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(phony_split);
  MS_EXCEPTION_IF_NULL(tensor_slice_info);
  MS_EXCEPTION_IF_NULL(orig_node->scope());
  // set scope
  auto orig_scope_name = orig_node->scope()->name();
  auto node_name = common::AnfAlgo::GetCNodeName(orig_node);
  std::string new_scope_name = orig_scope_name + "/" + node_name + "-phonysplit";
  phony_split->set_scope(std::make_shared<Scope>(new_scope_name));
  // set abstract
  std::vector<TypeId> output_types(slice_num, common::AnfAlgo::GetPrevNodeOutputInferDataType(orig_node, input_idx));
  std::vector<std::vector<int64_t>> output_shapes;
  auto ori_outshape = common::AnfAlgo::GetPrevNodeOutputInferShape(orig_node, input_idx);
  auto format = AnfAlgo::GetInputFormat(orig_node, input_idx);
  for (size_t slice_idx = 0; slice_idx < slice_num; ++slice_idx) {
    auto device_shape = tensor_slice_info->GetShapeBySliceIdx(slice_idx);
    auto shape_transform = ShapeTransform{format, kOpFormat_DEFAULT, device_shape, ori_outshape};
    if (!TuneShapeTransform::GetInstance().Progress(&shape_transform)) {
      MS_LOG(EXCEPTION) << "Call TuneShapeTransform Progress failed for node " << orig_node->fullname_with_scope()
                        << ", input index: " << input_idx;
    }
    output_shapes.push_back(std::move(shape_transform.dst_shape));
  }
  common::AnfAlgo::SetOutputInferTypeAndShape(output_types, output_shapes, phony_split.get());
  common::AnfAlgo::SetNodeAttr(kAttrNonTask, MakeValue(true), phony_split);
}

void SetKernelInfoForPhonySplit(const AnfNodePtr &phony_split, const KernelWithIndex &orig_node_with_input,
                                size_t slice_num) {
  MS_EXCEPTION_IF_NULL(phony_split);
  auto build_info = AnfAlgo::GetSelectKernelBuildInfo(orig_node_with_input.first);
  MS_EXCEPTION_IF_NULL(build_info);
  auto format = build_info->GetInputFormat(orig_node_with_input.second);
  auto device_type = build_info->GetInputDeviceType(orig_node_with_input.second);
  auto reshape_type = build_info->GetInputReshapeType(orig_node_with_input.second);
  // set kernel info
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  builder->SetKernelType(FFTS_PLUS_KERNEL);
  builder->SetInputsFormat({format});
  builder->SetInputsDeviceType({device_type});
  builder->SetInputsReshapeType({reshape_type});
  builder->SetOutputsFormat(std::vector<std::string>(slice_num, format));
  builder->SetOutputsDeviceType(std::vector<TypeId>(slice_num, device_type));
  builder->SetOutputsReshapeType(std::vector<std::string>(slice_num, reshape_type));
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), phony_split.get());
}

void SetAbstractAndScopeForPhonyConcat(const AnfNodePtr &orig_node, const AnfNodePtr &phony_concat, size_t output_idx) {
  MS_EXCEPTION_IF_NULL(orig_node);
  MS_EXCEPTION_IF_NULL(phony_concat);
  MS_EXCEPTION_IF_NULL(orig_node->scope());
  // set scope
  auto orig_scope_name = orig_node->scope()->name();
  auto node_name = common::AnfAlgo::GetCNodeName(orig_node);
  std::string new_scope_name = orig_scope_name + "/" + node_name + "-phonyconcat";
  phony_concat->set_scope(std::make_shared<Scope>(new_scope_name));
  // set abstract
  common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(orig_node, output_idx)},
                                              {common::AnfAlgo::GetOutputInferShape(orig_node, output_idx)},
                                              phony_concat.get());
  common::AnfAlgo::SetNodeAttr(kAttrNonTask, MakeValue(true), phony_concat);
}

template <typename T>
bool CheckVecSame(const std::vector<T> &vec) {
  if (vec.size() == 0) {
    return true;
  }
  auto first_item = vec[0];
  return std::all_of(vec.begin(), vec.end(), [first_item](const T &item) { return item == first_item; });
}

void SetKernelInfoForPhonyConcat(const AnfNodePtr &phony_concat, const std::vector<AnfNodePtr> &inputs) {
  MS_EXCEPTION_IF_NULL(phony_concat);
  std::vector<std::string> inputs_format;
  std::vector<TypeId> inputs_device_type;
  std::vector<std::string> inputs_reshape_type;
  GetNodesBuildInfo(inputs, &inputs_format, &inputs_device_type, &inputs_reshape_type);
  // check input
  if (!CheckVecSame(inputs_format) || !CheckVecSame(inputs_device_type) || !CheckVecSame(inputs_reshape_type)) {
    MS_LOG(EXCEPTION) << "The input kernel infos of PhonyConcat node[" << phony_concat->fullname_with_scope()
                      << "] is not same, with input formats are " << inputs_format << ", input device types are "
                      << inputs_device_type << ", input reshape types are " << inputs_reshape_type;
  }
  // set kernel info
  auto builder = std::make_shared<kernel::KernelBuildInfo::KernelBuildInfoBuilder>();
  builder->SetKernelType(FFTS_PLUS_KERNEL);
  builder->SetInputsFormat(inputs_format);
  builder->SetInputsDeviceType(inputs_device_type);
  builder->SetInputsReshapeType(inputs_reshape_type);
  builder->SetOutputsFormat({inputs_format[0]});
  builder->SetOutputsDeviceType({inputs_device_type[0]});
  builder->SetOutputsReshapeType({inputs_reshape_type[0]});
  AnfAlgo::SetSelectKernelBuildInfo(builder->Build(), phony_concat.get());
}
}  // namespace

void AssignPhonySplitAttr(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  std::vector<std::tuple<size_t, int64_t, int64_t>> split_info;
  GetPhonySplitOutputInfo(node, &split_info);
  std::vector<size_t> index_list;
  std::vector<int64_t> size_list;
  std::vector<int64_t> offset_list;
  for (const auto &info : split_info) {
    index_list.emplace_back(std::get<0>(info));
    size_list.emplace_back(std::get<1>(info));
    offset_list.emplace_back(std::get<2>(info));
  }
  common::AnfAlgo::SetNodeAttr(kAttrSplitInfoIndex, MakeValue(index_list), node);
  common::AnfAlgo::SetNodeAttr(kAttrSplitInfoSize, MakeValue(size_list), node);
  common::AnfAlgo::SetNodeAttr(kAttrSplitInfoOffset, MakeValue(offset_list), node);
  // TODO(lqk) : Add skip operator
  // common::AnfAlgo::SetNodeAttr(kAttrSkipRead, MakeValue(false), node);
}

void AssignPhonyConcatAttr(const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  // TODO(lqk) : Add skip operator
  // common::AnfAlgo::SetNodeAttr(kAttrSkipWrite, MakeValue(false), node);
}

AnfNodePtrList CreatePhonySplitWithGetItemList(const AnfNodePtr &input, const KernelWithIndex &orig_node_with_input,
                                               const KernelGraphPtr &graph, const TensorSliceInfoPtr &tensor_slice_info,
                                               size_t slice_num, uint32_t scope_id) {
  std::vector<AnfNodePtr> split_inputs = {NewValueNode(std::make_shared<Primitive>(kPhonySplitOpName)), input};
  auto phony_split = graph->NewCNode(split_inputs);
  MS_EXCEPTION_IF_NULL(phony_split);
  SetAbstractAndScopeForPhonySplit(orig_node_with_input.first, orig_node_with_input.second, phony_split,
                                   tensor_slice_info, slice_num);
  SetKernelInfoForPhonySplit(phony_split, orig_node_with_input, slice_num);
  common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(scope_id), phony_split);
  AnfNodePtrList get_item_list;
  CreateMultipleOutputsOfAnfNode(graph, phony_split, slice_num, &get_item_list);
  return get_item_list;
}

AnfNodePtr CreatePhonyConcat(const KernelWithIndex &real_input, const KernelGraphPtr &graph,
                             const NodeSliceInfoPtr &innode_slice_info, const AnfNodePtrList &innode_slice_nodes) {
  // create phony concat
  std::vector<AnfNodePtr> concat_inputs = {NewValueNode(std::make_shared<Primitive>(kPhonyConcatOpName))};
  std::copy(innode_slice_nodes.begin(), innode_slice_nodes.end(), std::back_inserter(concat_inputs));
  auto phony_concat = graph->NewCNode(concat_inputs);
  MS_EXCEPTION_IF_NULL(phony_concat);
  SetAbstractAndScopeForPhonyConcat(real_input.first, phony_concat, real_input.second);
  SetKernelInfoForPhonyConcat(phony_concat, innode_slice_nodes);
  common::AnfAlgo::SetNodeAttr(kAttrThreadScopeId, MakeValue(innode_slice_info->scope_id()), phony_concat);
  return phony_concat;
}
}  // namespace opt
}  // namespace mindspore
