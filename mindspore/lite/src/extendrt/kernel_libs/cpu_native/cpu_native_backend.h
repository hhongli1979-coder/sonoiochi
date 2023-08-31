/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_CPU_NATIVE_DELEGATE_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_CPU_NATIVE_DELEGATE_H_

#include <memory>
#include <utility>
#include <vector>
#include <string>
#include "ir/anf.h"
#include "src/infer/kernel.h"
#include "src/infer/context.h"
#include "src/extendrt/graph_compiler/compile_option.h"
#include "src/executor/sub_graph_kernel.h"
#include "src/extendrt/kernel_libs/cpu_native/compile_result_builder.h"
#include "src/extendrt/kernel_libs/kernel_selector/kernel_selector.h"

namespace mindspore::lite {
class CPUNativeBackend {
 public:
  CPUNativeBackend(CompileOptionPtr option, std::shared_ptr<Context> context)
      : compile_option_(std::move(option)), context_(std::move(context)) {}
  virtual ~CPUNativeBackend() = default;

  int Init();
  void ReplaceNodes(const std::shared_ptr<FuncGraph> &graph);
  InferKernel *Compile(const GraphSegmentPtr &segment, const std::vector<AnfNodePtr> &inputs,
                       const std::vector<AnfNodePtr> &outputs);

 private:
  kernel::SubGraphKernel *SelectKernel(const CompileResultPtr &node_list);

  CompileOptionPtr compile_option_{nullptr};
  std::shared_ptr<CompileResultBuilder> builder_{nullptr};
  const std::shared_ptr<Context> context_;
  InferContextPtr inner_context_{nullptr};
  std::shared_ptr<kernel::KernelSelector> kernel_selector_{nullptr};
};
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_CPU_NATIVE_DELEGATE_H_
