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
#include "backend/common/graph_kernel/set_infershape_functor.h"

#include <algorithm>
#include <memory>

#include "backend/common/graph_kernel/symbol_engine/symbol_engine.h"
#include "include/common/utils/anfalgo.h"
#include "ir/anf.h"
#include "kernel/graph_kernel/kernel_mod_with_infershape.h"
#include "include/backend/anf_runtime_algorithm.h"

namespace mindspore::graphkernel {
BaseShapePtr DvmInfer::InferShape(const CNodePtr &cnode, const AbstractBasePtrList &args) {
  kernel::KernelMod *kernel_mod = AnfAlgo::GetKernelMod(cnode);
  auto real_kernel = dynamic_cast<kernel::KernelModWithInferShape *>(kernel_mod);
  MS_EXCEPTION_IF_NULL(real_kernel);
  return real_kernel->InferShape(cnode, args);
}

bool Process(const AnfNodePtrList &cnodes, bool use_jit) {
  if (!use_jit) {
    return false;
  }

  bool changed = false;
  for (const auto &cnode : cnodes) {
    if (common::AnfAlgo::IsGraphKernel(cnode) && common::AnfAlgo::IsDynamicShape(cnode)) {
      common::AnfAlgo::SetNodeAttrSafely("infer_shape_functor", std::make_shared<DvmInfer>("dvm_infer_functor"), cnode);
      changed = true;
    }
  }
  return changed;
}

bool SetInferShapeFunctor::Run(const FuncGraphPtr &func_graph) {
  auto cnodes = TopoSort(func_graph->output(), SuccIncoming,
                         [](const AnfNodePtr &node) { return node->isa<CNode>() ? FOLLOW : EXCLUDE; });
  return Process(cnodes, true);
}
}  // namespace mindspore::graphkernel
