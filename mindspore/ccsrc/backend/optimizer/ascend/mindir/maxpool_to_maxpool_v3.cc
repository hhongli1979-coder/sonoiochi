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

#include "backend/optimizer/ascend/mindir/maxpool_to_maxpool_v3.h"

#include <vector>
#include <memory>

#include "ops/op_utils.h"
#include "utils/utils.h"
#include "utils/ms_context.h"
#include "backend/optimizer/common/helper.h"
#include "runtime/device/kernel_info.h"
#include "backend/session/anf_runtime_algorithm.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kMaxPoolInputNum = 2;
constexpr size_t kMaxPoolAttrAxisNum = 4;
constexpr size_t kMaxPoolGradInputNum = 4;
constexpr size_t kMaxPoolV3OutputNum = 1;

CNodePtr CreateMaxPoolV3(const FuncGraphPtr &graph, const CNodePtr &maxpool) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(maxpool);
  if (maxpool->inputs().size() != kMaxPoolInputNum) {
    MS_LOG(EXCEPTION) << "MaxPool's input number should be " << (kMaxPoolInputNum - 1) << ", but got "
                      << (maxpool->inputs().size() - 1);
  }
  std::vector<AnfNodePtr> maxpool_v3_inputs = {NewValueNode(std::make_shared<Primitive>(kMaxPoolV3OpName)),
                                               maxpool->input(kIndex1)};
  auto maxpool_v3 = graph->NewCNode(maxpool_v3_inputs);
  MS_EXCEPTION_IF_NULL(maxpool_v3);
  maxpool_v3->set_scope(maxpool->scope());

  // MaxPoolWithArgmax's second output is argmax, whose datatype is uint16 and with same shape as first output
  auto types = {AnfAlgo::GetOutputInferDataType(maxpool, 0)};
  auto out_shape = {AnfAlgo::GetOutputInferShape(maxpool, 0)};
  AnfAlgo::SetOutputInferTypeAndShape(types, out_shape, maxpool_v3.get());
  return maxpool_v3;
}

void SetNodeAttrs(const CNodePtr &maxpool, const CNodePtr &maxpool_v3) {
  auto strides = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(maxpool, kAttrStrides);
  auto ksize = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(maxpool, kAttrKernelSize);
  auto pads = AnfAlgo::GetNodeAttr<std::vector<int64_t>>(maxpool, "pads");
  auto global_pooling = AnfAlgo::GetNodeAttr<bool>(maxpool, "global_pooling");
  auto ceil_mode = AnfAlgo::GetNodeAttr<bool>(maxpool, "ceil_mode");
  if (strides.size() != kMaxPoolAttrAxisNum) {
    MS_LOG(EXCEPTION) << "MaxPool's attr strides has wrong axis number, should be " << kMaxPoolAttrAxisNum
                      << ", but got " << strides.size();
  }
  if (ksize.size() != kMaxPoolAttrAxisNum) {
    MS_LOG(EXCEPTION) << "MaxPool's attr ksize has wrong axis number, should be " << kMaxPoolAttrAxisNum << ", but got "
                      << ksize.size();
  }
  if (pads.size() != kMaxPoolAttrAxisNum) {
    MS_LOG(EXCEPTION) << "MaxPool's attr pads has wrong axis number, should be " << kMaxPoolAttrAxisNum << ", but got "
                      << pads.size();
  }
  // note that strides and ksize change from (1, 1, x, y) to (1, x, y, 1)
  strides[kIndex1] = strides[kIndex2];
  strides[kIndex2] = strides[kIndex3];
  strides[kIndex3] = 1;

  ksize[kIndex1] = ksize[kIndex2];
  ksize[kIndex2] = ksize[kIndex3];
  ksize[kIndex3] = 1;

  AnfAlgo::CopyNodeAttrs(maxpool, maxpool_v3);
  AnfAlgo::SetNodeAttr("global_pooling", MakeValue(global_pooling), maxpool_v3);
  AnfAlgo::SetNodeAttr("ceil_mode", MakeValue(ceil_mode), maxpool_v3);
  AnfAlgo::SetNodeAttr("pads", MakeValue(pads), maxpool_v3);
}
}  // namespace

const BaseRef MaxPool2MaxPoolV3::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto max_pool_prim = std::make_shared<Primitive>(kMaxPoolOpName);
  return VectorRef({max_pool_prim, Xs});
}

const AnfNodePtr MaxPool2MaxPoolV3::Process(const FuncGraphPtr &graph, const AnfNodePtr &node, const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);

  auto kernel_graph = graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);

  auto maxpool = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(maxpool);

  if (GetCNodePrimitive(maxpool)->GetAttr("pad_mode")->ToString() != "CALCULATED") {
    MS_LOG(WARNING) << "pad_mode not is 'pad' use maxpool.";
    return nullptr;
  }

  auto maxpool_v3 = CreateMaxPoolV3(graph, maxpool);
  SetNodeAttrs(maxpool, maxpool_v3);
  return maxpool_v3;
}
}  // namespace opt
}  // namespace mindspore
