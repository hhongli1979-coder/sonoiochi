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

#include "backend/optimizer/ascend/mindir/conv2d_backprop_filter_unify_mindir.h"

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

bool NeedUpdate(const CNodePtr &conv2d_backfil) {
  MS_EXCEPTION_IF_NULL(conv2d_backfil);
  auto group = LongToSize(AnfAlgo::GetNodeAttr<int64_t>(conv2d_backfil, kAttrGroup));
  if (group == 1) {
    return false;
  }
  auto data_format = AnfAlgo::GetNodeAttr<std::string>(conv2d_backfil, kAttrDataFormat);
  if (data_format != "NCHW") {
    MS_LOG(EXCEPTION) << "Conv2DBackpropFilter only supports NCHW when group > 1, but got " << data_format;
  }
  auto in_channel = AnfAlgo::GetPrevNodeOutputInferShape(conv2d_backfil, 1)[1];
  auto out_channel = AnfAlgo::GetPrevNodeOutputInferShape(conv2d_backfil, 0)[1];
  if (group != in_channel || group != out_channel) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropFilter's attr group should be equal to in_channel and out_channel when "
                      << "group > 1, but got group: " << group << " in_channel: " << in_channel
                      << " out_channel: " << out_channel;
  }
  return true;
}

CNodePtr CreateDepthwiseConvBackpropFilter(const FuncGraphPtr &graph, const CNodePtr &conv2d_backfil) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(conv2d_backfil);
  if (conv2d_backfil->inputs().size() != kConv2DBackpropInputNum) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropFilter's input number should be " << kConv2DBackpropInputNum - 1 << ", but got "
                      << conv2d_backfil->inputs().size() - 1;
  }
  auto filter_size = GetValue<std::vector<int64_t>>(conv2d_backfil->input(3)->cast<ValueNodePtr>()->value());
  // swap axis 0 and 1 of filter shape, but don't swap twice since some node share same filter_size valuenode
  // when the filter_size value is same.
  if (filter_size[0] != 1) {
    std::swap(filter_size[0], filter_size[1]);
    conv2d_backfil->input(3)->cast<ValueNodePtr>()->set_value(MakeValue(filter_size));
  }
  std::vector<AnfNodePtr> depth_conv_backfil_inputs = {
    NewValueNode(std::make_shared<Primitive>(kDepthwiseConv2dNativeBackpropFilterOpName)), conv2d_backfil->input(2),
    conv2d_backfil->input(3), conv2d_backfil->input(1)};
  auto depth_conv_backfil = graph->NewCNode(depth_conv_backfil_inputs);
  MS_EXCEPTION_IF_NULL(depth_conv_backfil);
  depth_conv_backfil->set_scope(conv2d_backfil->scope());

  auto types = {AnfAlgo::GetOutputInferDataType(conv2d_backfil, 0)};
  std::vector<size_t> out_shape = AnfAlgo::GetOutputInferShape(conv2d_backfil, 0);
  if (out_shape.size() != kConv2DAxisNum) {
    MS_LOG(EXCEPTION) << "Conv2DBackpropFilter's output axis number should be " << kConv2DAxisNum << ", but got "
                      << out_shape.size();
  }
  std::swap(out_shape[0], out_shape[1]);
  auto shapes = {out_shape};
  AnfAlgo::SetOutputInferTypeAndShape(types, shapes, depth_conv_backfil.get());
  return depth_conv_backfil;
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

CNodePtr CreateTranspose(const FuncGraphPtr &graph, const CNodePtr &conv2d_backfil,
                         const CNodePtr &depth_conv_backfil) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(conv2d_backfil);
  MS_EXCEPTION_IF_NULL(depth_conv_backfil);
  auto perm = std::vector<int64_t>{1, 0, 2, 3};
  std::vector<AnfNodePtr> transpose_inputs = {NewValueNode(std::make_shared<Primitive>(kTransposeOpName)),
                                              depth_conv_backfil, CreatePermValueNode(graph, perm)};
  auto transpose = graph->NewCNode(transpose_inputs);
  MS_EXCEPTION_IF_NULL(transpose);
  transpose->set_abstract(conv2d_backfil->abstract());
  transpose->set_scope(conv2d_backfil->scope());

  auto input_names = std::vector<std::string>{"x", "perm"};
  auto output_names = std::vector<std::string>{"output"};
  AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(input_names), transpose);
  AnfAlgo::SetNodeAttr(kAttrOutputNames, MakeValue(output_names), transpose);
  return transpose;
}

void SetNodeAttrs(const CNodePtr &conv2d_backfil, const CNodePtr &depth_conv_backfil) {
  auto input_names = std::vector<std::string>{"input", "filter_size", "dout"};
  AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(input_names), depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrOutputNames, conv2d_backfil, depth_conv_backfil);
  auto stride = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(conv2d_backfil, kAttrStride);
  if (stride.size() == 2) {
    stride.insert(stride.begin(), 2, 1);
  }
  AnfAlgo::SetNodeAttr(kAttrStride, MakeValue(stride), depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrKernelSize, conv2d_backfil, depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrDilation, conv2d_backfil, depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrDataFormat, conv2d_backfil, depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrPadList, kAttrPads, conv2d_backfil, depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrPadMode, conv2d_backfil, depth_conv_backfil);
  AnfAlgo::CopyNodeAttr(kAttrPad, conv2d_backfil, depth_conv_backfil);
  AnfAlgo::SetNodeAttr(kAttrMode, MakeValue(3), depth_conv_backfil);
  AnfAlgo::SetNodeAttr(kAttrChannelMultiplier, MakeValue(1), depth_conv_backfil);
}
}  // namespace

const BaseRef Conv2DBackpropFilterUnifyMindIR::DefinePattern() const {
  VarPtr dout = std::make_shared<Var>();
  VarPtr input = std::make_shared<Var>();
  VarPtr filter_size = std::make_shared<Var>();
  MS_EXCEPTION_IF_NULL(dout);
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(filter_size);
  VectorRef pattern({prim::kPrimConv2DBackpropFilter, dout, input, filter_size});
  return pattern;
}

const AnfNodePtr Conv2DBackpropFilterUnifyMindIR::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                                          const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto conv2d_backfil = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(conv2d_backfil);
  if (!NeedUpdate(conv2d_backfil)) {
    return nullptr;
  }

  auto depth_conv_backfil = CreateDepthwiseConvBackpropFilter(graph, conv2d_backfil);
  SetNodeAttrs(conv2d_backfil, depth_conv_backfil);
  auto transpose = CreateTranspose(graph, conv2d_backfil, depth_conv_backfil);

  auto manager = graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  (void)manager->Replace(conv2d_backfil, transpose);
  return transpose;
}
}  // namespace opt
}  // namespace mindspore
