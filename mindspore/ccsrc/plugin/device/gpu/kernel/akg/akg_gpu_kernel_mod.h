/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AKG_GPU_AKG_GPU_KERNEL_MOD_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AKG_GPU_AKG_GPU_KERNEL_MOD_H_
#include <cuda.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <array>
#include <memory>
#include <map>
#include <utility>
#include "kernel/kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_mod.h"
#include "include/common/utils/anfalgo.h"
#include "kernel/common_utils.h"

namespace mindspore {
namespace kernel {
struct GpuKernelMeta {
  CUfunction func_addr_;
  CUmodule module_;
  std::vector<uint32_t> thread_info_;
  GpuKernelMeta(CUfunction funcAddr, CUmodule module, const std::vector<uint32_t> &thread_info)
      : func_addr_(funcAddr), module_(module), thread_info_(thread_info) {}
};
using GpuKernelMetaPtr = std::shared_ptr<GpuKernelMeta>;

class AkgGpuKernelManager {
 public:
  AkgGpuKernelManager();
  virtual ~AkgGpuKernelManager() {
    for (auto iter = infotable_.begin(); iter != infotable_.end(); ++iter) {
      CUresult ret = cuModuleUnload(iter->second->module_);
      if (ret != CUDA_SUCCESS && ret != CUDA_ERROR_DEINITIALIZED) {
        const char *msg = nullptr;
        cuGetErrorName(ret, &msg);
        MS_LOG(ERROR) << "Unload GPU Module failed. cuModuleUnload error message: " << msg;
      }
    }
  }
  CUresult GetFunction(const KernelPackPtr &kernel_pack, bool force_reload, std::vector<uint32_t> *thread_info,
                       CUfunction *func);

 private:
  std::unordered_map<std::string, GpuKernelMetaPtr> infotable_;
};
using AkgGpuKernelManagerPtr = std::shared_ptr<AkgGpuKernelManager>;

class AkgGpuKernelMod : public GpuKernelMod {
 public:
  explicit AkgGpuKernelMod(const KernelPackPtr &kernel_pack);
  virtual ~AkgGpuKernelMod() {}

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;

  static AkgGpuKernelManagerPtr kernel_manager_;
  std::string GetKernelName() { return kernel_name_; }
  KernelPackPtr GetKernelPack() { return kernel_pack_; }
  std::vector<KernelAttr> GetOpSupport() override { return {}; }

 private:
  KernelPackPtr kernel_pack_;
  std::vector<uint32_t> thread_info_;
  CUfunction kernel_addr_{nullptr};
};

struct CudaGraphInfo {
  CUgraph graph_{nullptr};
  CUgraphExec graph_exec_{nullptr};
  bool is_build_{false};
  void CudaGraphLaunch(CUstream stream);
};
using CudaGraphInfoPtr = std::shared_ptr<CudaGraphInfo>;

struct CudaGraphNodeInfo {
  CUgraphNode graph_node_;
  CUDA_KERNEL_NODE_PARAMS parameter_;
  std::vector<size_t> dependencies_nodes_index_;
  std::vector<int> offset_input_list_;
  std::vector<int> offset_output_list_;
  std::vector<int> offset_workspace_list_;
  CudaGraphNodeInfo(CUgraphNode graph_node, CUDA_KERNEL_NODE_PARAMS parameter,
                    std::vector<size_t> dependencies_nodes_index, const std::vector<int> &offset_input_list,
                    const std::vector<int> &offset_output_list, const std::vector<int> &offset_workspace_list)
      : graph_node_(graph_node),
        parameter_(parameter),
        dependencies_nodes_index_(dependencies_nodes_index),
        offset_input_list_(offset_input_list),
        offset_output_list_(offset_output_list),
        offset_workspace_list_(offset_workspace_list) {}
};
using CudaGraphNodeInfoPtr = std::shared_ptr<CudaGraphNodeInfo>;

class AkgGpuCudaGraphKernelMod : public GpuKernelMod {
 public:
  AkgGpuCudaGraphKernelMod(const std::vector<KernelPackPtr> &kernel_pack_list,
                           const std::vector<std::array<std::vector<size_t>, 3>> &input_output_workspace_list)
      : kernel_pack_list_(kernel_pack_list), input_output_workspace_list_(input_output_workspace_list);
  virtual ~AkgGpuCudaGraphKernelMod() {}
  void init(const std::vector<AnfNodePtr> &nodes, const FuncGraphPtr &fun_graph,
            const std::vector<std::array<std::vector<size_t>, 3>> &list, const std::vector<size_t> &workspace_list,
            const std::map<std::pair<std::string, int>, int> &input_map,
            const std::map<std::pair<std::string, int>, int> &output_map);
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  static AkgGpuKernelManagerPtr kernel_manager_;

 private:
  std::pair<CudaGraphNodeInfoPtr, std::vector<CUgraphNode>> GetGraphAndNodeInfo(size_t index);

  std::vector<CUfunction> kernel_addr_list_;
  std::unordered_map<std::string, int> node_name_to_graph_node_index_;
  std::vector<KernelPackPtr> kernel_pack_list_;
  std::vector<std::array<std::vector<size_t>, 3>> input_output_workspace_list_;
  CudaGraphInfoPtr graph_info_;
  std::vector<CudaGraphNodeInfoPtr> kernel_node_list_;
};

class AkgGpuKernelModDebug : public AkgGpuKernelMod {
 public:
  explicit AkgGpuKernelModDebug(const KernelPackPtr &kernel_pack) : AkgGpuKernelMod(kernel_pack) {}
  virtual ~AkgGpuKernelModDebug() {}
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) {
    auto ptr = reinterpret_cast<CUstream>(stream_ptr);
    CUresult before_launch = cuStreamSynchronize(ptr);
    const char *msg = nullptr;
    if (before_launch != CUDA_SUCCESS) {
      cuGetErrorName(before_launch, &msg);
      MS_LOG(ERROR) << "before_launch sycn failed, Kernel name is : " << kernel_name_ << ", Error message: " << msg;
    }
    auto result = AkgGpuKernelMod::Launch(inputs, workspace, outputs, stream_ptr);
    CUresult after_launch = cuStreamSynchronize(ptr);
    if (after_launch != CUDA_SUCCESS) {
      cuGetErrorName(after_launch, &msg);
      MS_LOG(ERROR) << "after_launch sycn failed, Kernel name is : " << kernel_name_ << ", Error message: " << msg;
    }
    return result;
  }
};
using AkgGpuCudaGraphKernelModPtr = std::shared_ptr<AkgGpuCudaGraphKernelMod>;
using AkgGpuKernelModPtr = std::shared_ptr<AkgGpuKernelMod>;
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AKG_GPU_AKG_GPU_KERNEL_MOD_H_
