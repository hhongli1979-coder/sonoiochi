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

#include "plugin/device/gpu/optimizer/replace_reshape_transform_pattern.h"

#include <memory>
#include <vector>
#include <string>

#include "base/base.h"
#include "include/backend/kernel_graph.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "kernel/kernel_build_info.h"
#include "mindspore/core/ops/array_ops.h"

namespace mindspore {
namespace opt {
const BaseRef ReplaceReshapeTransposePattern::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VarPtr shape = std::make_shared<Var>();
  VarPtr perm1 = std::make_shared<Var>();
  VarPtr perm2 = std::make_shared<Var>();
  VectorRef reshape = VectorRef({prim::kPrimReshape, X, shape});
  VectorRef transpose1 = VectorRef({prim::kPrimTranspose, reshape, perm1});
  VectorRef transpose2 = VectorRef({prim::kPrimTranspose, transpose1, perm2});
  return transpose2;
}

void SetReshapeOpBuildInfo(const std::string &output_format, const AnfNodePtr &node) {
  MS_EXCEPTION_IF_NULL(node);
  auto input_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, 0);
  auto output_type = common::AnfAlgo::GetOutputInferDataType(node, 0);
  kernel::KernelBuildInfo::KernelBuildInfoBuilder builder;
  builder.SetInputsFormat({kOpFormat_DEFAULT, kOpFormat_DEFAULT});
  builder.SetInputsDeviceType({input_type, kNumberTypeInt64});
  builder.SetOutputsFormat({output_format});
  builder.SetOutputsDeviceType({output_type});
  builder.SetKernelType(UNKNOWN_KERNEL_TYPE);
  builder.SetProcessor(kernel::Processor::CUDA);
  AnfAlgo::SetSelectKernelBuildInfo(builder.Build(), node.get());
}

const AnfNodePtr ReplaceReshapeTransposePattern::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                         const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_LOG(DEBUG) << "Process node:" << node->fullname_with_scope();
  FuncGraphManagerPtr manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  auto transpose_node_2 = utils::cast<CNodePtr>(node);
  auto transpose_node_1 = utils::cast<CNodePtr>(common::AnfAlgo::GetInputNode(transpose_node_2, 0));
  auto reshape_node = utils::cast<CNodePtr>(common::AnfAlgo::GetInputNode(transpose_node_1, 0));

  auto users_map = manager->node_users();
  if (users_map[reshape_node].size() != 1 || users_map[transpose_node_1].size() != 1) {
    return nullptr;
  }
  auto output_shape = AnfAlgo::GetOutputDeviceShape(transpose_node_2, 0);
  auto output_format = AnfAlgo::GetOutputFormat(transpose_node_2, 0);
  auto reshape_output_shape = AnfAlgo::GetOutputDeviceShape(reshape_node, 0);
  auto reshape_output_format = AnfAlgo::GetOutputFormat(reshape_node, 0);
  if (reshape_output_shape == output_shape && reshape_output_format == "DefaultFormat" && output_format == "NHWC") {
    if (reshape_output_shape.size() != kDim4) {
      return nullptr;
    }
    auto kernel_graph = graph->cast<std::shared_ptr<session::KernelGraph>>();
    MS_EXCEPTION_IF_NULL(kernel_graph);

    std::vector<AnfNodePtr> reshape_inputs = {NewValueNode(prim::kPrimReshape),
                                              common::AnfAlgo::GetInputNode(reshape_node, 0)};
    ShapeVector new_shape{reshape_output_shape[kIndex0], reshape_output_shape[kIndex3], reshape_output_shape[kIndex1],
                          reshape_output_shape[kIndex2]};
    auto shape_tensor = std::make_shared<tensor::Tensor>(new_shape);
    auto shape_node = kernel_graph->NewValueNode(shape_tensor);
    kernel_graph->AddValueNodeToGraph(shape_node);
    reshape_inputs.push_back(shape_node);
    auto new_reshape_node = graph->NewCNode(reshape_inputs);
    auto types = {common::AnfAlgo::GetOutputInferDataType(transpose_node_2, 0)};
    auto shapes = {AnfAlgo::GetOutputDetailShape(transpose_node_2, 0)};
    common::AnfAlgo::SetOutputTypeAndDetailShape(types, shapes, new_reshape_node.get());
    SetReshapeOpBuildInfo(output_format, new_reshape_node);
    manager->Replace(reshape_node, new_reshape_node);
    return new_reshape_node;
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
