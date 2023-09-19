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

#ifndef MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_KERNELS_ASCEND_GE_SUBGRAPH_KERNEL_H_
#define MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_KERNELS_ASCEND_GE_SUBGRAPH_KERNEL_H_

#include <string>
#include <utility>
#include <vector>
#include <memory>
#include "extendrt/kernel/base_kernel.h"
#include "ops/base_operator.h"
#include "src/extendrt/delegate/ascend_ge/ge_graph_executor.h"
#include "src/extendrt/delegate/ascend_ge/ge_utils.h"
#include "src/common/mutable_tensor_impl.h"

namespace mindspore {
constexpr auto kDataFlowGraphType = "data_flow";
namespace kernel {
struct DelegateGraphInfo {
  std::vector<MutableTensorImplPtr> inputs;
  std::vector<std::string> input_names;
  std::vector<MutableTensorImplPtr> outputs;
  std::vector<std::string> output_names;
};

class AscendGESubgraphKernel : public BaseKernel {
 public:
  AscendGESubgraphKernel() = delete;

  AscendGESubgraphKernel(const AscendGESubgraphKernel &kernel) = delete;

  AscendGESubgraphKernel(AscendGESubgraphKernel &&other) = delete;

  AscendGESubgraphKernel &operator=(const AscendGESubgraphKernel &kernel) = delete;

  AscendGESubgraphKernel &operator=(AscendGESubgraphKernel &&src) = delete;

  AscendGESubgraphKernel(const std::vector<InferTensor *> &inputs, const std::vector<InferTensor *> &outputs,
                         InferPrimitive prim, std::shared_ptr<Context> ctx, const ConfigInfos &config)
      : BaseKernel(prim, inputs, outputs, nullptr), context_(std::move(ctx)), config_infos_(config) {}

  int Prepare() override;
  bool InferShapeDone() const override { return true; }
  int InferShape() override { return mindspore::lite::RET_OK; }
  int PreProcess() override { return mindspore::lite::RET_OK; }
  int PostProcess() override { return mindspore::lite::RET_OK; }
  int Execute() override;

 protected:
  int InitGeGraphExecutor();
  Status InitGraphInputsOutputs(const FuncGraphPtr &graph, DelegateGraphInfo *graph_info_ptr);
  Status UpdateGraphInputsOutputs(uint32_t graph_id, DelegateGraphInfo *graph_info_ptr);

 protected:
  FuncGraphPtr subgraph_{nullptr};
  const std::shared_ptr<Context> context_;
  ConfigInfos config_infos_;
  std::shared_ptr<GeGraphExecutor> graph_executor_{nullptr};
  uint32_t graph_id_{0};
  DelegateGraphInfo graph_info_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_DELEGATE_ASCEND_GE_KERNELS_ASCEND_GE_SUBGRAPH_KERNEL_H_
