/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_IR_IR_UTILS_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_IR_IR_UTILS_H_
#include "ir/anf.h"
#include "pipeline/pynative/base.h"
#include "pipeline/pynative/grad/variable.h"
#include "include/backend/kernel_graph.h"
#include "frontend/expander/bprop/bprop.h"

namespace mindspore {
namespace pynative {
namespace autograd {
enum class SpecialType { kZerosLikeType = 0, kOnesLikeType = 1 };
using CallBackFn = std::function<VectorRef(const VectorRef &arg_list)>;

bool IsPrimNeedGrad(const PrimitivePtr &prim);
bool NeedGrad(const std::vector<ValuePtr> &input_values);
bool IsZerosLikeNode(const AnfNodePtr &node);
ValuePtr GetFakeZeroTensor();
AnfNodePtr BuildSpecialNode(const KernelGraphPtr &tape, const ValuePtr &value, const abstract::AbstractBasePtr &abs,
                            const SpecialType &type);
AnfNodePtr BuildSparseTensorNode(const KernelGraphPtr &tape, const ValuePtr &sparse_value,
                                 const AnfNodePtr &dout_value_node);
void SetGradMetaData(const ValuePtr &value, const VariablePtr &variable, const ParameterPtr &param = nullptr);
// Create fake bprop
void BuildFakeBpropCNode(const CNodePtr &cnode, std::vector<CNodePtr> *outputs);
CallBackFn CreateGraphCallBack(const FuncGraphPtr &call_graph, const std::string &cache_key, bool is_control_flow);
void ClearGraphCallStaticCache();
}  // namespace autograd
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_GRAD_IR_IR_UTILS_H_
