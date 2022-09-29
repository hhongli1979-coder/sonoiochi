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
#ifndef MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_BPROP_EXPANDER_BPROP_EXPANDER_H_
#define MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_BPROP_EXPANDER_BPROP_EXPANDER_H_

#include "expander/expander.h"
#include "common/graph_kernel/bprop_expander/bprop_irbuilder.h"
#include "include/common/visible.h"

namespace mindspore {
namespace expander {
namespace bprop {
/// \brief BpropExpander is the expander to build a bprop graph according to the forward operator.
class BpropExpander : public Expander {
 public:
  BpropExpander(DoutUser *dout_user) : dout_user_(dout_user) {}
  AnfNodePtr Run(const AnfNodePtr &node) override;

 protected:
  NodePtrList ExtractInputs(const CNodePtr &cnode, const IRBuilderPtr &ir_builder);
  DoutUser *dout_user_{nullptr};
};
}  // namespace bprop
}  // namespace expander

/// \brief BuildBprop
COMMON_EXPORT void BuildBprop(const CNodePtr &cnode, std::vector<CNodePtr> *outputs,
                              expander::bprop::DoutUser *dout_user);
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_COMMON_GRAPH_KERNEL_BPROP_EXPANDER_BPROP_EXPANDER_H_
