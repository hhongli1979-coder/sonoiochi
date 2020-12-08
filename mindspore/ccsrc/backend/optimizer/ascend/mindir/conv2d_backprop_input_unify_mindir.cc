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

#include "backend/optimizer/ascend/mindir/conv2d_backprop_input_unify_mindir.h"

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
constexpr size_t kConv2DBackpropInputNum = 4;
constexpr size_t kConv2DAxisNum = 4;
constexpr auto kAttrPadList = "pad_list";
constexpr auto kAttrPads = "pads";
constexpr auto kAttrMode = "mode";
constexpr auto kAttrChannelMultiplier = "channel_multiplier";

bool NeedUpdate(const CNodePtr &conv2d_backin) {
  MS_EXCEPTION_IF_NULL(conv2d_backin);
  auto group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(conv2d_backin, kAttrGroup));
  if (group == 1) {
    return false;
  }
  auto data_format = AnfAlgo::GetNodeAttr<std::string>(conv2d_backin, kAttrDataFormat);
  if (data_format != "NCHW") {
    MS_LOG(EXCEPTION) << "Conv2DBackpropInput only supports NCHW when group > 1, but got " << data_format;
  }
  auto out_channel = AnfAlgo::GetPrevNodeOutputInferShape(conv2d_backin, 0)[1];
  auto in_channel = AnfAlgo::GetOutputInferShape(conv2d_backin, 0)[1];
  if (group != in_channel || group != out_channel) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropInput's attr group should be equal to in_channel and out_channel when "
                      << "group > 1, but got group: " << group << " in_channel: " << in_channel
                      << " out_channel: " << out_channel;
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

CNodePtr CreateTranspose(const FuncGraphPtr &graph, const CNodePtr &conv2d_backin) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(conv2d_backin);
  if (conv2d_backin->inputs().size() != kConv2DBackpropInputNum) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropInput's input number should be " << kConv2DBackpropInputNum - 1 << ", but got "
                      << conv2d_backin->inputs().size() - 1;
  }
  auto perm = std::vector<int64_t>{1, 0, 2, 3};
  std::vector<AnfNodePtr> transpose_inputs = {NewValueNode(std::make_shared<Primitive>(kTransposeOpName)),
                                              conv2d_backin->input(2), CreatePermValueNode(graph, perm)};
  auto transpose = graph->NewCNode(transpose_inputs);
  MS_EXCEPTION_IF_NULL(transpose);
  transpose->set_scope(conv2d_backin->scope());

  auto types = {AnfAlgo::GetPrevNodeOutputInferDataType(conv2d_backin, 1)};
  auto out_shape = AnfAlgo::GetPrevNodeOutputInferShape(conv2d_backin, 1);
  if (out_shape.size() != kConv2DAxisNum) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropInput's output axis number should be " << kConv2DAxisNum << ", but got "
                      << out_shape.size();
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

CNodePtr CreateDepthwiseConvBackpropInput(const FuncGraphPtr &graph, const CNodePtr &conv2d_backin,
                                          const CNodePtr &transpose) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(conv2d_backin);
  if (conv2d_backin->inputs().size() != kConv2DBackpropInputNum) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropInput's input number should be " << kConv2DBackpropInputNum - 1 << ", but got "
                      << conv2d_backin->inputs().size() - 1;
  }
  std::vector<AnfNodePtr> depth_conv_backin_inputs = {
    NewValueNode(std::make_shared<Primitive>(kDepthwiseConv2dNativeBackpropInputOpName)), conv2d_backin->input(3),
    transpose, conv2d_backin->input(1)};
  auto depth_conv_backin = graph->NewCNode(depth_conv_backin_inputs);
  MS_EXCEPTION_IF_NULL(depth_conv_backin);
  depth_conv_backin->set_abstract(conv2d_backin->abstract());
  depth_conv_backin->set_scope(conv2d_backin->scope());
  return depth_conv_backin;
}

void SetNodeAttrs(const CNodePtr &conv2d_backin, const CNodePtr &depth_conv_backin) {
  auto input_names = std::vector<std::string>{"input_size", "filter", "dout"};
  AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(input_names), depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrOutputNames, conv2d_backin, depth_conv_backin);
  auto stride = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(conv2d_backin, kAttrStride);
  if (stride.size() == 2) {
    stride.insert(stride.begin(), 2, 1);
  }
  AnfAlgo::SetNodeAttr(kAttrStride, MakeValue(stride), depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrKernelSize, conv2d_backin, depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrDilation, conv2d_backin, depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrDataFormat, conv2d_backin, depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrPadList, kAttrPads, conv2d_backin, depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrPadMode, conv2d_backin, depth_conv_backin);
  AnfAlgo::CopyNodeAttr(kAttrPad, conv2d_backin, depth_conv_backin);
  AnfAlgo::SetNodeAttr(kAttrMode, MakeValue(3), depth_conv_backin);
  AnfAlgo::SetNodeAttr(kAttrChannelMultiplier, MakeValue(1), depth_conv_backin);
}
}  // namespace

const BaseRef Conv2DBackpropInputUnifyMindIR::DefinePattern() const {
  VarPtr dout = std::make_shared<Var>();
  VarPtr weight = std::make_shared<Var>();
  VarPtr input_size = std::make_shared<Var>();
  MS_EXCEPTION_IF_NULL(dout);
  MS_EXCEPTION_IF_NULL(weight);
  MS_EXCEPTION_IF_NULL(input_size);
  VectorRef pattern({prim::kPrimConv2DBackpropInput, dout, weight, input_size});
  return pattern;
}

const AnfNodePtr Conv2DBackpropInputUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                         const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto conv2d_backin = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(conv2d_backin);
  if (!NeedUpdate(conv2d_backin)) {
    return nullptr;
  }

  auto transpose = CreateTranspose(graph, conv2d_backin);
  auto depth_conv_backin = CreateDepthwiseConvBackpropInput(graph, conv2d_backin, transpose);
  SetNodeAttrs(conv2d_backin, depth_conv_backin);
  return depth_conv_backin;
}
}  // namespace opt
}  // namespace mindspore
