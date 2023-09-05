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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_SHAPE_PACKET_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_SHAPE_PACKET_KERNEL_MOD_H_
#include <functional>
#include <memory>
#include <vector>

#include "backend/common/graph_kernel/symbol_engine/integrated_kernel_mod.h"
#include "ops/shape_packet.h"

namespace mindspore {
namespace kernel {
using MemcpyAsyncFunc = std::function<bool(void *, const void *, size_t, void *)>;
struct ShapePacketCallback {
  MemcpyAsyncFunc memcpy_async;
};
class BACKEND_EXPORT ShapePacketKernelMod : public IntegratedKernelMod {
 public:
  ShapePacketKernelMod() = default;
  explicit ShapePacketKernelMod(const OrderedMap<AnfNodePtr, KernelArgs> &kernel_args_map,
                                const ShapePacketCallback &callback);
  ~ShapePacketKernelMod() override = default;

  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

 protected:
  ShapeArray QueryOutputShapes(const AnfNodePtr &kernel) const override;
  bool UpdateMem(const CNodePtr &kernel, KernelArgs *args) override;
  bool LaunchInnerKernel(const AnfNodePtr &kernel, const std::vector<kernel::AddressPtr> &inputs,
                         const std::vector<kernel::AddressPtr> &workspaces,
                         const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr) override;

 private:
  void OptimizeMemTensor();
  bool ShapeCalcAsyncMemSet(const AnfNodePtr &kernel, const std::vector<AddressPtr> &output_addrs, void *stream_ptr);

  ShapePacketCallback callback_;
  size_t shape_type_size_;
  SymbolEnginePtr symbol_engine_{nullptr};
};

using ShapePacketGpuKernelModPtr = std::shared_ptr<ShapePacketKernelMod>;
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_SHAPE_PACKET_KERNEL_MOD_H_
