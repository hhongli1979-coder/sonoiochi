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

#ifndef MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_INTEGRATED_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_INTEGRATED_KERNEL_MOD_H_
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <optional>
#include <utility>
#include <tuple>

#include "kernel/kernel.h"
#include "kernel/common_utils.h"
#include "kernel/framework_utils.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "ops/shape_packet.h"

namespace mindspore {
namespace kernel {
enum class MemType { kInnerWorkspace = 0, kInput, kOutput };
std::ostream &operator<<(std::ostream &os, MemType t);

class BaseMemManager {
 public:
  BaseMemManager() = default;
  virtual ~BaseMemManager() { ReInit(); }

  virtual void ReInit() { total_size_ = 0; }
  virtual size_t AllocMem(size_t size) {
    auto cur_offset = total_size_;
    size = AlignSize(size);
    total_size_ += size;
    return cur_offset;
  }
  virtual void ReleaseMem(size_t base_offset, size_t size) {}
  virtual std::vector<size_t> GetMemUse() { return {total_size_}; }
  virtual std::pair<size_t, size_t> GetIdxAndOffset(size_t offset) { return std::make_pair(0, offset); }

  size_t AlignSize(size_t size) {
    const size_t kMemAlignBase = 32;
    return ((size + kMemAlignBase - 1) / kMemAlignBase) * kMemAlignBase;
  }

 private:
  size_t total_size_{0};
};
using BaseMemManagerPtr = std::shared_ptr<BaseMemManager>;

class MemTensor {
 public:
  MemTensor() = default;
  explicit MemTensor(const BaseMemManagerPtr &mng) : mem_mng_(mng) { offset_ = 0; }
  ~MemTensor() = default;

  void IncTotalRefCnt(size_t cnt = 1) { total_ref_ += cnt; }
  void IncRefCnt(size_t cnt = 1);
  void DecRefCnt(size_t cnt = 1);
  int RefCnt() { return cur_ref_; }
  void SetRefCnt(int ref_cnt) { cur_ref_ = ref_cnt; }
  void set_index(size_t idx);
  size_t index() const;
  void set_offset(size_t offset);
  size_t offset() const;
  void set_size(size_t size) { size_ = size; }
  size_t size() const { return size_; }
  void set_type(MemType type) { type_ = type; }
  MemType type() const { return type_; }
  std::string ToString() const;

 private:
  void ResetRefCnt() { cur_ref_ = total_ref_; }

  union {
    size_t index_;
    size_t offset_;
  };
  size_t size_{0};
  MemType type_{MemType::kInnerWorkspace};
  int total_ref_{0};
  int cur_ref_{-1};
  BaseMemManagerPtr mem_mng_{nullptr};
};
using MemTensorPtr = std::shared_ptr<MemTensor>;
std::ostream &operator<<(std::ostream &os, const MemTensorPtr &st);

struct MemTensorArgs {
  std::vector<size_t> input_ids;
  std::vector<size_t> workspace_ids;
  std::vector<size_t> output_ids;
};

using AddressArgs = std::tuple<std::vector<AddressPtr>, std::vector<AddressPtr>, std::vector<AddressPtr>>;

class BACKEND_EXPORT IntegratedKernelMod : public KernelMod {
 public:
  explicit IntegratedKernelMod(const OrderedMap<AnfNodePtr, KernelArgs> &kernel_args_map);
  ~IntegratedKernelMod() override = default;

  int Resize(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
             const std::vector<KernelTensorPtr> &outputs, const std::map<uint32_t, tensor::TensorPtr> &) override;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspaces,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

  std::vector<KernelAttr> GetOpSupport() override;

 protected:
  bool Init(const BaseOperatorPtr &base_operator, const std::vector<KernelTensorPtr> &inputs,
            const std::vector<KernelTensorPtr> &outputs) override;

  virtual ShapeArray QueryOutputShapes(const AnfNodePtr &kernel) const;
  virtual bool UpdateMem(const CNodePtr &kernel, KernelArgs *args);
  virtual bool LaunchInnerKernel(const AnfNodePtr &kernel, const std::vector<kernel::AddressPtr> &inputs,
                                 const std::vector<kernel::AddressPtr> &workspaces,
                                 const std::vector<kernel::AddressPtr> &outputs, void *stream_ptr);

  void CheckArgsValid() const;
  std::optional<AddressArgs> GetLaunchArgs(const AnfNodePtr &kernel, const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &workspaces,
                                           const std::vector<AddressPtr> &outputs);

  AnfNodePtrList outer_inputs_;
  AnfNodePtrList inner_kernels_;
  std::vector<session::KernelWithIndex> inner_output_anchors_;

  BaseMemManagerPtr mem_mng_{nullptr};
  std::vector<MemTensorPtr> mem_tensors_;
  OrderedMap<AnfNodePtr, MemTensorArgs> tensor_args_map_;
  // cache inner kernels' infer_shapes and device_shapes
  HashMap<AnfNodePtr, std::pair<ShapeArray, ShapeArray>> node_shape_cache_;

 private:
  std::string PrintLaunchArgs(const std::vector<kernel::AddressPtr> &inputs,
                              const std::vector<kernel::AddressPtr> &workspaces,
                              const std::vector<kernel::AddressPtr> &outputs) const;
  std::string PrintMemTensorArgs(const MemTensorArgs &args) const;
  void DumpArgs() const;
  std::vector<AddressPtr> GetAddressVector(const std::vector<size_t> &tensor_ids, const std::vector<AddressPtr> &inputs,
                                           const std::vector<AddressPtr> &workspaces,
                                           const std::vector<AddressPtr> &outputs);

  std::vector<MemTensorArgs> outer_input_tensor_args_;
  OrderedMap<AnfNodePtr, KernelArgs> kernel_args_map_;
  std::map<size_t, AddressPtr> address_map_;
};
using IntegratedKernelModPtr = std::shared_ptr<IntegratedKernelMod>;
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_BACKEND_COMMON_GRAPH_KERNEL_SYMBOL_ENGINE_SHAPE_PACKET_KERNEL_MOD_H_
