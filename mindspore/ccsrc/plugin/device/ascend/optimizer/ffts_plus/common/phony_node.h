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

#ifndef MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_PHONY_NODE_H_
#define MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_PHONY_NODE_H_
#include <string>
#include <vector>
#include <utility>
#include <tuple>
#include "base/base.h"
#include "ir/anf.h"
#include "backend/common/session/kernel_graph.h"
#include "plugin/device/ascend/optimizer/ffts_plus/common/slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/tensor_slice_info.h"
#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/node_slice_info.h"

namespace mindspore {
namespace opt {
using KernelWithIndex = std::pair<AnfNodePtr, size_t>;

void AssignPhonySplitAttr(const AnfNodePtr &node);
void AssignPhonyConcatAttr(const AnfNodePtr &node);

AnfNodePtrList CreatePhonySplitWithGetItemList(const AnfNodePtr &input, const KernelWithIndex &orig_node_with_input,
                                               const KernelGraphPtr &graph, const TensorSliceInfoPtr &tensor_slice_info,
                                               size_t slice_num, uint32_t scope_id);

AnfNodePtr CreatePhonyConcat(const KernelWithIndex &real_input, const KernelGraphPtr &graph,
                             const NodeSliceInfoPtr &innode_slice_info, const AnfNodePtrList &innode_slice_nodes);
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_OPTIMIZER_ASCEND_FFTSPLUS_COMMON_PHONY_NODE_H_
