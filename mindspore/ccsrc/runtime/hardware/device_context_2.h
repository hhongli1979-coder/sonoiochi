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

#ifndef MINDSPORE_CCSRC_RUNTIME_HARDWARE_DEVICE_CONTEXT_2_H_
#define MINDSPORE_CCSRC_RUNTIME_HARDWARE_DEVICE_CONTEXT_2_H_

#include <type_traits>
#include <vector>
#include "ir/anf.h"
#include "ir/func_graph.h"
#include "utils/log_adapter.h"
#include "kernel/kernel.h"
#include "runtime/device/device_address.h"
#include "runtime/collective/collective_communication_lib.h"
#include "backend/common/session/kernel_graph.h"

namespace mindspore {
namespace xxx {
class DeviceResManager;
class GraphExecutor;
class KernelExecutor;

enum class RunMode {
  kGraphMode,
  kKernelMode,
};

class DeviceContext {
 public:
  DeviceContext()
      : device_res_manager_(std::make_shared<class DeviceResManager>()),
        graph_executor_(std::make_shared<class GraphExecutor>()),
        kernel_executor_(std::make_shared<class KernelExecutor>()) {}
  virtual ~DeviceContext() = default;
  virtual void Init() { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual void Finalize() { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual bool CheckOpSupport(const FuncGraphPtr &graph) const { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual enum RunMode GetRunMode(const FuncGraphPtr &graph) const {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }

  DeviceResManager &DeviceResManager() const { return *device_res_manager_; }
  GraphExecutor &GraphExecutor() const { return *graph_executor_; }
  KernelExecutor &KernelExecutor() const { return *kernel_executor_; }

 protected:
  std::shared_ptr<class DeviceResManager> device_res_manager_;
  std::shared_ptr<class GraphExecutor> graph_executor_;
  std::shared_ptr<class KernelExecutor> kernel_executor_;
};

class DeviceResManager {
 public:
  virtual ~DeviceResManager() = default;
  virtual void BindDeviceToCurrentThread() { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual void *AllocateMemory(size_t mem_size) { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual void FreeMemory(void *mem) { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual std::vector<void *> AllocateContinuousMemory(const std::vector<size_t> &mem_sizes) {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }
  virtual device::DeviceAddressPtr CreateDeviceAddress(void *const device_ptr, size_t device_size,
                                                       const std::string &format, TypeId type_id,
                                                       const ShapeVector &shape) const {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }
  virtual void Barrier() { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual bool LoadCollectiveCommLib() { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  device::CollectiveCommunicationLib *collective_comm_lib() const { return collective_comm_lib_; }

 protected:
  device::CollectiveCommunicationLib *collective_comm_lib_;
};

class GraphExecutor {
 public:
  virtual ~GraphExecutor() = default;
  virtual bool CompileGraph(const FuncGraphPtr &graph) { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual bool RunGraph(const FuncGraphPtr &graph, const std::vector<tensor::Tensor> &inputs,
                        std::vector<tensor::Tensor> *outputs) {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }
};

class KernelExecutor {
 public:
  virtual ~KernelExecutor() = default;
  virtual void OptimizeGraph(const KernelGraphPtr &graph) { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual void CreateKernel(const KernelGraphPtr &graph) { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual void PreprocessBeforeRun(const KernelGraphPtr &graph) { MS_LOG(EXCEPTION) << "Unimplemented interface."; }
  virtual void LaunchKernel(const CNodePtr &kernel, const std::vector<kernel::AddressPtr> &inputs,
                            const std::vector<kernel::AddressPtr> &workspace,
                            const std::vector<kernel::AddressPtr> &outputs) {
    MS_LOG(EXCEPTION) << "Unimplemented interface.";
  }
};

template <class... Args>
class DeviceInterface : public DeviceContext {};

template <>
class DeviceInterface<> : public DeviceContext {};

template <class T, class... Args>
class DeviceInterface<T, Args...> : public DeviceInterface<Args...> {
 public:
  DeviceInterface() {
    if constexpr (std::is_base_of_v<DeviceResManager, T>) {
      DeviceContext::device_res_manager_ = std::make_shared<T>();
    } else if constexpr (std::is_base_of_v<GraphExecutor, T>) {
      DeviceContext::graph_executor_ = std::make_shared<T>();
    } else if constexpr (std::is_base_of_v<KernelExecutor, T>) {
      DeviceContext::kernel_executor_ = std::make_shared<T>();
    }
  }

 private:
  template <typename = std::enable_if_t<std::is_base_of_v<DeviceResManager, T> || std::is_base_of_v<GraphExecutor, T> ||
                                        std::is_base_of_v<KernelExecutor, T>>>
  void Assert() {}
};

/************************** example ************************/
// XPU A only support kernel mode
class XpuAResManager : public DeviceResManager {};
class XpuAKernelExecutor : public KernelExecutor {};
class XpuADevice : public DeviceInterface<XpuAKernelExecutor, XpuAResManager> {};

// XPU B only support graph mode
class XpuBResManager : public DeviceResManager {};
class XpuBGraphExecutor : public GraphExecutor {};
class XpuBDevice : public DeviceInterface<XpuBGraphExecutor, XpuBResManager> {};

// XPU C support both kernel/graph mode
class XpuCResManager : public DeviceResManager {};
class XpuCKernelExecutor : public KernelExecutor {};
class XpuCGraphExecutor : public GraphExecutor {};
class XpuCDevice : public DeviceInterface<XpuCGraphExecutor, XpuCKernelExecutor, XpuCResManager> {};

// Wrong usage
// class XpuDDevice : public DeviceInterface {};
// class XpuDDevice : public DeviceInterface<KernelGraph> {};
// class XpuDDevice : public DeviceInterface<SinkMode> {};
// class XpuDDevice : public DeviceInterface<int> {};

}  // namespace xxx
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_RUNTIME_HARDWARE_DEVICE_CONTEXT_2_H_