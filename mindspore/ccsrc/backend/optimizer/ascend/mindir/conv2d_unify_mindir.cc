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

#include "backend/optimizer/ascend/mindir/conv2d_unify_mindir.h"

#include <vector>
#include <string>
#include <memory>
#include <utility>

#include "utils/utils.h"
#include "utils/ms_context.h"
#include "backend/optimizer/common/helper.h"
#include "runtime/device/kernel_info.h"
#include "backend/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kConv2DAxisNum = 4;
constexpr auto kAttrOffsetA = "offset_a";
constexpr auto kAttrPadList = "pad_list";
constexpr auto kAttrPads = "pads";
constexpr auto kAttrMode = "mode";
constexpr auto kAttrChannelMultiplier = "channel_multiplier";

bool NeedUpdate(const CNodePtr &conv2d) {
  MS_EXCEPTION_IF_NULL(conv2d);
  auto group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(conv2d, kAttrGroup));
  if (group == 1) {
    return false;
  }
  auto data_format = AnfAlgo::GetNodeAttr<std::string>(conv2d, kAttrDataFormat);
  if (data_format != "NCHW") {
    MS_LOG(EXCEPTION) << "Conv2D only supports NCHW when group > 1, but got " << data_format;
  }
  auto in_channel = AnfAlgo::GetPrevNodeOutputInferShape(conv2d, 0)[1];
  auto out_channel = AnfAlgo::GetOutputInferShape(conv2d, 0)[1];
  if (group != in_channel || group != out_channel) {
    MS_LOG(EXCEPTION) << "Conv2D's attr group should be equal to in_channel and out_channel when group > 1, but got "
                      << "group: " << group << " in_channel: " << in_channel << " out_channel: " << out_channel;
  }
  return true;
}

ValueNodePtr CreatePermValueNode(const FuncGraphPtr &func_graph, const std::vector<int64_t> &perm) {
  MS_EXCEPTION_IF_NULL(func_graph);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);
  std::vector<ValuePtr> axis_values{};
  abstract::AbstractBasePtrList abs{};
  for (const auto &axis : perm) {
    axis_values.push_back(MakeValue(axis));
    abs.push_back(std::make_shared<abstract::AbstractScalar>(axis));
  }
  auto perm_value_tuple = std::make_shared<ValueTuple>(axis_values);
  MS_EXCEPTION_IF_NULL(perm_value_tuple);
  auto abstract = std::make_shared<abstract::AbstractTuple>(abs);
  MS_EXCEPTION_IF_NULL(abstract);
  auto perm_value = kernel_graph->NewValueNode(abstract, perm_value_tuple);
  MS_EXCEPTION_IF_NULL(perm_value);
  kernel_graph->AddValueNodeToGraph(perm_value);
  return perm_value;
}

CNodePtr CreateTranspose(const FuncGraphPtr &graph, const CNodePtr &conv2d) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(conv2d);
  if (conv2d->inputs().size() != kConvInputNum) {
    MS_LOG(EXCEPTION) << "Conv2D's input number should be " << kConvInputNum - 1 << ", but got "
                      << conv2d->inputs().size() - 1;
  }
  auto perm = std::vector<int64_t>{1, 0, 2, 3};
  std::vector<AnfNodePtr> transpose_inputs = {NewValueNode(std::make_shared<Primitive>(kTransposeOpName)),
                                              conv2d->input(2), CreatePermValueNode(graph, perm)};
  auto transpose = graph->NewCNode(transpose_inputs);
  MS_EXCEPTION_IF_NULL(transpose);
  transpose->set_scope(conv2d->scope());

  auto types = {AnfAlgo::GetPrevNodeOutputInferDataType(conv2d, 1)};
  auto out_shape = AnfAlgo::GetPrevNodeOutputInferShape(conv2d, 1);
  if (out_shape.size() != kConv2DAxisNum) {
    MS_LOG(EXCEPTION) << "Conv2D's output axis number should be " << kConv2DAxisNum << ", but got " << out_shape.size();
  }
  std::swap(out_shape[0], out_shape[1]);
  auto shapes = {out_shape};
  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, transpose.get());

  auto input_names = std::vector<std::string>{"x", "perm"};
  auto output_names = std::vector<std::string>{"output"};
  AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(input_names), transpose);
  AnfAlgo::SetNodeAttr(kAttrOutputNames, MakeValue(output_names), transpose);
  return transpose;
}

CNodePtr CreateDepthwiseConv(const FuncGraphPtr &graph, const CNodePtr &conv2d, const CNodePtr &transpose) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(conv2d);
  if (conv2d->inputs().size() != kConvInputNum) {
    MS_LOG(EXCEPTION) << "Conv2D's input number should be " << kConvInputNum - 1 << ", but got "
                      << conv2d->inputs().size() - 1;
  }
  std::vector<AnfNodePtr> depth_conv_inputs = {NewValueNode(std::make_shared<Primitive>(kDepthwiseConv2dNativeOpName)),
                                               conv2d->input(1), transpose};
  auto depth_conv = graph->NewCNode(depth_conv_inputs);
  MS_EXCEPTION_IF_NULL(depth_conv);
  depth_conv->set_abstract(conv2d->abstract());
  depth_conv->set_scope(conv2d->scope());
  return depth_conv;
}

void SetNodeAttrs(const CNodePtr &conv2d, const CNodePtr &depth_conv) {
  AnfAlgo::CopyNodeAttr(kAttrInputNames, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrOutputNames, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrStride, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrKernelSize, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrDilation, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrDataFormat, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrOffsetA, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrPadList, kAttrPads, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrPadMode, conv2d, depth_conv);
  AnfAlgo::CopyNodeAttr(kAttrPad, conv2d, depth_conv);
  AnfAlgo::SetNodeAttr(kAttrMode, MakeValue(3), depth_conv);
  AnfAlgo::SetNodeAttr(kAttrChannelMultiplier, MakeValue(1), depth_conv);
}
}  // namespace

const BaseRef Conv2DUnifyMindIR::DefinePattern() const {
  VarPtr X = std::make_shared<Var>();
  VarPtr W = std::make_shared<Var>();
  MS_EXCEPTION_IF_NULL(X);
  MS_EXCEPTION_IF_NULL(W);
  VectorRef pattern({prim::kPrimConv2D, X, W});
  return pattern;
}

const AnfNodePtr Conv2DUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto conv2d = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(conv2d);
  if (!NeedUpdate(conv2d)) {
    return nullptr;
  }

  auto transpose = CreateTranspose(graph, conv2d);
  auto depth_conv = CreateDepthwiseConv(graph, conv2d, transpose);
  SetNodeAttrs(conv2d, depth_conv);
  return depth_conv;
}
}  // namespace opt
}  // namespace mindspore
