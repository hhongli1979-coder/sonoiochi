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
#include "common/graph_kernel/bprop_expander/bprop_irbuilder.h"

namespace mindspore::expander::bprop {
class BpropMatMul : public BpropIRBuilder {
 public:
  using BpropIRBuilder::BpropIRBuilder;

 protected:
  NodePtrList Expand(const NodePtrList &inputs) override {
    // auto ta = GetValue<bool>();
    // auto tb = GetValue<bool>(GetAttr("transpose_b"));
    auto ta = false;
    auto tb = false;
    auto x = inputs[0];
    auto w = inputs[1];
    auto out = GetOutput();
    auto dout = GetDout();
    NodePtr dx;
    NodePtr dw;
    if (ta) {
      dx = op->MatMul(w, dout, (ta && tb), (ta || (!tb)));
    } else {
      dx = op->MatMul(dout, w, (ta && tb), (ta || (!tb)));
    }
    if (tb) {
      dw = op->MatMul(dout, x, ((!ta) || tb), (ta && tb));
    } else {
      dw = op->MatMul(x, dout, ((!ta) || tb), (ta && tb));
    }
    return {dx, dw};
  }
};

BPROP_IRBUILDER_REGISTER("MatMul", BpropMatMul);
BPROP_IRBUILDER_REGISTER("AddN", BpropMatMul);
BPROP_IRBUILDER_REGISTER("Custom_<lambda>_475faf3a6697498123ba8881708cf74f147c874df7dcbeb219713e6a547096c5",
                         BpropMatMul);
}  // namespace mindspore::expander::bprop
