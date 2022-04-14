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
#include "plugin/device/ascend/optimizer/ir_fusion/conv2d_backprop_input_dilation_fusion.h"
#include <memory>
#include <vector>
#include "backend/common/session/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "backend/common/optimizer/helper.h"
#include "include/common/utils/utils.h"
#include "utils/trace_base.h"
#include "plugin/device/ascend/hal/device/lic_manager.h"

namespace mindspore {
namespace opt {
namespace {
constexpr auto kConv2DbpInputNum = 2;
constexpr auto kConv2DbpInput0 = 0;
constexpr auto kConv2DbpInput1 = 1;
constexpr auto kAttrInputSizes = "input_sizes";
constexpr auto kStrideDimNum = 4;
constexpr auto kAttrStride = "stride";
bool GetHW(const AnfNodePtr &node, const std::vector<int64_t> &sizes, int64_t *sh, int64_t *sw) {
  // currently mindspore only support kOpFormat_NCHW
  auto format = kOpFormat_NCHW;  // AnfAlgo::GetInputFormat(node->cast<CNodePtr>(), kConv2DbpInput0);
  if (format == kOpFormat_NCHW) {
    *sh = sizes[kDim2];
    *sw = sizes[kDim3];
  } else if (format == kOpFormat_NHWC) {
    *sh = sizes[kDim1];
    *sw = sizes[kDim2];
  } else if (format == kOpFormat_HWCN) {
    *sh = sizes[kDim0];
    *sw = sizes[kDim1];
  } else {
    MS_LOG(INFO) << "Only support NCHW, NHWC, HWCN.";
    return false;
  }
  return true;
}

bool CheckSupported(const AnfNodePtr &input) {
  if (input == nullptr) {
    return false;
  }
  if (!common::AnfAlgo::HasNodeAttr(kAttrStride, input->cast<CNodePtr>())) {
    MS_LOG(INFO) << "The node " << input->DebugString() << " has no " << kAttrStride << " attr.";
    return false;
  }
  int64_t sh = 0;
  int64_t sw = 0;
  auto stride_size = common::AnfAlgo::GetNodeAttr<std::vector<int64_t>>(input, kAttrStride);
  if (stride_size.size() != kStrideDimNum) {
    return false;
  }
  if (!GetHW(input, stride_size, &sh, &sw)) {
    return false;
  }
  int64_t fh = 0;
  int64_t fw = 0;
  auto filter_size = common::AnfAlgo::GetPrevNodeOutputInferShape(input, kConv2DbpInput1);
  if (filter_size.size() != kStrideDimNum) {
    return false;
  }
  stride_size[kDim0] = filter_size[kDim0];
  stride_size[kDim1] = filter_size[kDim1];
  stride_size[kDim2] = filter_size[kDim2];
  stride_size[kDim3] = filter_size[kDim3];
  if (!GetHW(input, stride_size, &fh, &fw)) {
    return false;
  }
  if (sh == 2 && fh == 1) {
    return true;
  }
  return false;
}
}  // namespace
const BaseRef Conv2dBackpropInputDilationFusion::DefinePattern() const {
  VectorRef pattern({conv2d_bp_input_var_, x0_, x1_});
  return pattern;
}
AnfNodePtr Conv2dBackpropInputDilationFusion::CreateConv2DbpInput(const FuncGraphPtr &func_graph,
                                                                  const AnfNodePtr &node, const AnfNodePtr &grad,
                                                                  const EquivPtr &equiv) const {
  std::vector<AnfNodePtr> inputs;
  inputs.emplace_back(NewValueNode(std::make_shared<Primitive>(prim::kPrimConv2DBackpropInput->name())));
  inputs.emplace_back(GetAnfNodeByVar(equiv, x0_));
  inputs.emplace_back(GetAnfNodeByVar(equiv, x1_));
  auto new_node = NewCNode(inputs, func_graph);
  MS_EXCEPTION_IF_NULL(new_node);
  new_node->set_scope(node->scope());
  new_node->set_abstract(node->abstract());
  common::AnfAlgo::CopyNodeAttrs(node, new_node);
  auto types = {common::AnfAlgo::GetOutputInferDataType(node, 0)};
  auto shapes = common::AnfAlgo::GetOutputInferShape(grad, 0);
  auto filter_size = common::AnfAlgo::GetPrevNodeOutputInferShape(node, kConv2DbpInput1);
  shapes[kDim1] = filter_size[kDim1];
  common::AnfAlgo::SetOutputInferTypeAndShape(types, {shapes}, new_node.get());
  common::AnfAlgo::SetNodeAttr(kAttrStride, MakeValue(std::vector<int64_t>{1, 1, 1, 1}), new_node);
  std::vector<int64_t> input_sizes;
  input_sizes.push_back(shapes[kDim0]);
  input_sizes.push_back(shapes[kDim1]);
  input_sizes.push_back(shapes[kDim2]);
  input_sizes.push_back(shapes[kDim3]);
  common::AnfAlgo::SetNodeAttr(kAttrInputSizes, MakeValue(std::vector<int64_t>{input_sizes}), new_node);
  return new_node;
}
AnfNodePtr Conv2dBackpropInputDilationFusion::CreateDilation(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                             const AnfNodePtr &grad,
                                                             const std::vector<AnfNodePtr> &ins) const {
  std::vector<AnfNodePtr> dilation_inputs = {NewValueNode(std::make_shared<Primitive>("Dilation")), ins[0]};
  auto dilation = NewCNode(dilation_inputs, func_graph);
  MS_EXCEPTION_IF_NULL(dilation);
  dilation->set_scope(node->scope());
  auto output_shape = common::AnfAlgo::GetOutputInferShape(node, 0);
  output_shape[kDim2] -= 1;
  output_shape[kDim3] -= 1;
  auto shapes = {output_shape};
  common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(grad, 0)}, {shapes},
                                              dilation.get());
  common::AnfAlgo::SetNodeAttr("dilations", MakeValue(std::vector<int64_t>{1, 1, 2, 2, 1}), dilation);
  common::AnfAlgo::SetNodeAttr("padding_value", MakeValue<float>(0.0), dilation);
  common::AnfAlgo::SetNodeAttr("pads", MakeValue(std::vector<int64_t>{0, 0, 1, 1, 0}), dilation);
  return dilation;
}

AnfNodePtr Conv2dBackpropInputDilationFusion::CreatePad(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                        const AnfNodePtr &grad,
                                                        const std::vector<AnfNodePtr> &ins) const {
  std::vector<AnfNodePtr> pad_inputs = {NewValueNode(std::make_shared<Primitive>("Pad")), ins[0]};
  auto pad = NewCNode(pad_inputs, func_graph);
  pad->set_scope(node->scope());
  auto shapes = {common::AnfAlgo::GetOutputInferShape(node, 0)};
  common::AnfAlgo::SetOutputInferTypeAndShape({common::AnfAlgo::GetOutputInferDataType(node, 0)}, {shapes}, pad.get());
  common::AnfAlgo::SetNodeAttr("paddings", MakeValue(std::vector<std::vector<int64_t>>{{0, 0}, {0, 0}, {0, 1}, {0, 1}}),
                               pad);
  return pad;
}

const AnfNodePtr Conv2dBackpropInputDilationFusion::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                            const EquivPtr &equiv) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  MS_CHECK_CUBE_VECTOR_NOT_SPLIT();
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  if (GetBoolAttr(cnode, kAttrVisited)) {
    return nullptr;
  }
  auto input = common::AnfAlgo::GetInputNode(cnode, 0);
  if (!CheckSupported(cnode)) {
    MS_LOG(INFO) << "Op stride not support Conv2dBackpropInput and Dilation split.";
    return nullptr;
  }

  AnfNodePtr conv = CreateConv2DbpInput(graph, node, input, equiv);
  common::AnfAlgo::SetNodeAttr(kAttrVisited, MakeValue(true), conv);
  AnfNodePtr dilation = CreateDilation(graph, node, input, {conv});
  AnfNodePtr pad = CreatePad(graph, node, input, {dilation});

  return pad;
}
}  // namespace opt
}  // namespace mindspore