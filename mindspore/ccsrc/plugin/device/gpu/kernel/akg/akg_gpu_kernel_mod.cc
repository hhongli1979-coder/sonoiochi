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

#include "plugin/device/gpu/kernel/akg/akg_gpu_kernel_mod.h"

#include <algorithm>
#include "nlohmann/json.hpp"
#include "utils/ms_utils.h"
#include "backend/common/session/anf_runtime_algorithm.h"

namespace mindspore {
namespace kernel {
namespace {
static const char *_cudaGetErrorEnum(CUresult error) {
  const char *msg = nullptr;
  cuGetErrorName(error, &msg);
  return msg;
}

template <typename T>
void check(T result, char const *const func, const char *const file, int const line) {
  if (result) {
    MS_LOG(EXCEPTION) << "CUDA error at " << file << ":" << line << " code=" << static_cast<unsigned int>(result) << "("
                      << _cudaGetErrorEnum(result) << ")"
                      << " " << func;
  }
}

#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)

std::string GetAnfNodeKernelName(const AnfNodePtr &kernel_node) {
  auto kernel_mod = AnfAlgo::GetKernelMod(kernel_node);
  auto akg_kernel_mod = static_cast<AkgGpuKernelMod *>(kernel_mod);
  MS_EXCEPTION_IF_NULL(akg_kernel_mod);
  return akg_kernel_mod->GetKernelName();
}
}  // namespace
using std::fstream;
using std::string;
using std::vector;

const int MAX_REGISTER_PER_THREAD_BLOCK = 65536;
const int REGISTER_UNIT_IN_WARP = 256;
const int WARP_SIZE = 32;
const int WARP_ALLOC_GRAN = 4;

AkgGpuKernelManagerPtr AkgGpuKernelMod::kernel_manager_ = std::make_shared<AkgGpuKernelManager>();
AkgGpuKernelManagerPtr AkgGpuCudaGraphKernelMod::kernel_manager_ = std::make_shared<AkgGpuKernelManager>();
AkgCudaGraphManagerPtr AkgGpuCudaGraphKernelMod::cuda_graph_manager_ = std::make_shared<AkgCudaGraphManager>();

AkgGpuKernelManager::AkgGpuKernelManager() {}

CUresult AkgGpuKernelManager::GetFunction(const KernelPackPtr &kernel_pack, bool force_reload,
                                          vector<uint32_t> *thread_info, CUfunction *func) {
  if (kernel_pack->GetJson() == nullptr || kernel_pack->GetJson()->contents == nullptr ||
      kernel_pack->GetKernel() == nullptr || kernel_pack->GetKernel()->contents == nullptr) {
    MS_LOG(ERROR) << "GPU:Invalid kernel pack, json or kernel is nullptr.";
    return CUDA_ERROR_INVALID_IMAGE;
  }
  auto js = nlohmann::json::parse(kernel_pack->GetJson()->contents,
                                  kernel_pack->GetJson()->contents + kernel_pack->GetJson()->len);
  string fn = js["kernelName"];
  if (!force_reload) {
    auto iter = infotable_.find(fn);
    if (iter != infotable_.end()) {
      auto kernelmeta = iter->second;
      *thread_info = kernelmeta->thread_info_;
      *func = kernelmeta->func_addr_;
      return CUDA_SUCCESS;
    }
  }
  (void)thread_info->emplace_back(js["blockIdx.x"]);
  (void)thread_info->emplace_back(js["blockIdx.y"]);
  (void)thread_info->emplace_back(js["blockIdx.z"]);
  (void)thread_info->emplace_back(js["threadIdx.x"]);
  (void)thread_info->emplace_back(js["threadIdx.y"]);
  (void)thread_info->emplace_back(js["threadIdx.z"]);

  CUmodule module;
  CUjit_option options[1];
  options[0] = CU_JIT_MAX_REGISTERS;
  void *values[1];
  int total_threads = thread_info->at(3) * thread_info->at(4) * thread_info->at(5);
  int total_warps = std::ceil(static_cast<float>(total_threads) / static_cast<float>(WARP_SIZE));
  int limit_warps = (total_warps + WARP_ALLOC_GRAN - 1) / WARP_ALLOC_GRAN * WARP_ALLOC_GRAN;
  int total_register_unit_nums = MAX_REGISTER_PER_THREAD_BLOCK / REGISTER_UNIT_IN_WARP;
  int register_unit_nums_per_warp = total_register_unit_nums / limit_warps;
  int64_t register_nums = (register_unit_nums_per_warp * REGISTER_UNIT_IN_WARP) / WARP_SIZE;
  values[0] = reinterpret_cast<void *>(register_nums);
  checkCudaErrors(cuModuleLoadDataEx(&module, kernel_pack->GetKernel()->contents, 1, options, values));
  checkCudaErrors(cuModuleGetFunction(func, module, fn.c_str()));
  infotable_[fn] = std::make_shared<GpuKernelMeta>(*func, module, *thread_info);
  return CUDA_SUCCESS;
}

AkgGpuKernelMod::AkgGpuKernelMod(const KernelPackPtr &kernel_pack) : kernel_pack_(kernel_pack) {
  if (kernel_pack != nullptr) {
    auto js = kernel_pack->GetJson();
    if (js != nullptr) {
      auto parsed_js = nlohmann::json::parse(js->contents, js->contents + js->len);
      kernel_name_ = parsed_js["kernelName"];
    }
  }
}

bool AkgGpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                             const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  const int BX = 0;
  const int BY = 1;
  const int BZ = 2;
  const int TX = 3;
  const int TY = 4;
  const int TZ = 5;
  if (stream_ptr == 0) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr. Kernel name: " << kernel_name_;
    return false;
  }
  if (kernel_pack_ == nullptr) {
    MS_LOG(ERROR) << "kernel pack should not be nullptr. Kernel name: " << kernel_name_;
    return false;
  }
  if (kernel_addr_ == nullptr) {
    checkCudaErrors(kernel_manager_->GetFunction(kernel_pack_, false, &thread_info_, &kernel_addr_));
  }
  std::vector<void *> runtimeargs;
  runtimeargs.reserve(inputs.size() + outputs.size() + workspace.size());
  (void)std::transform(std::begin(inputs), std::end(inputs), std::back_inserter(runtimeargs),
                       [](const AddressPtr &input) { return reinterpret_cast<void *>(&(input->addr)); });
  (void)std::transform(std::begin(outputs), std::end(outputs), std::back_inserter(runtimeargs),
                       [](const AddressPtr &output) { return reinterpret_cast<void *>(&(output->addr)); });
  if (!workspace.empty()) {
    (void)std::transform(std::begin(workspace), std::end(workspace), std::back_inserter(runtimeargs),
                         [](const AddressPtr &addr) { return reinterpret_cast<void *>(&(addr->addr)); });
  }
  checkCudaErrors(cuLaunchKernel(kernel_addr_, thread_info_[BX], thread_info_[BY], thread_info_[BZ], thread_info_[TX],
                                 thread_info_[TY], thread_info_[TZ], 0, reinterpret_cast<CUstream>(stream_ptr),
                                 reinterpret_cast<void **>(&runtimeargs[0]), 0));
  return true;
}

AkgGpuCudaGraphKernelMod::AkgGpuCudaGraphKernelMod(const KernelPackPtr &kernel_pack) : kernel_pack_(kernel_pack) {
  if (kernel_pack != nullptr) {
    auto js = kernel_pack->GetJson();
    if (js != nullptr) {
      auto parsed_js = nlohmann::json::parse(js->contents, js->contents + js->len);
      kernel_name_ = parsed_js["kernelName"];
    }
  }
}
void CudaGraphInfo::CudaGraphLaunch() {
  count_++;
  if (count_ == node_number_) {
    if (!is_build_) {
      checkCudaErrors(cuGraphInstantiate_v2(&graph_exec_, graph_, NULL, NULL, 0));
    }
    checkCudaErrors(cuGraphLaunch(graph_exec_, *stream_list_.rbegin()));
    for (auto &stream : stream_list_) {
      checkCudaErrors(cuStreamSynchronize(stream));
    }
    stream_list_.clear();
    is_build_ |= true;
    count_ = 0;
  }
}

void AkgCudaGraphManager::AddGraphNodeInfo(const std::vector<AnfNodePtr> &nodes) {
  CUgraph graph;
  CUgraphExec graph_exec = nullptr;
  size_t graph_id = graph_list_.size();
  cuGraphCreate(&graph, 0);
  (void)graph_list_.emplace_back(std::make_shared<CudaGraphInfo>(graph, graph_exec, nodes.size()));
  for (auto &kernel_node : nodes) {
    CUgraphNode graph_node = nullptr;
    CUDA_KERNEL_NODE_PARAMS parameter;
    std::vector<size_t> dependencies_nodes;
    std::string kernel_name = GetAnfNodeKernelName(kernel_node);
    kernel_name_to_kernel_node_id_[kernel_name] = kernel_node_list_.size();
    auto &inputs = kernel_node->cast<CNodePtr>()->inputs();
    for (auto &input : inputs) {
      if (!common::AnfAlgo::IsGraphKernel(input)) {
        continue;
      }
      std::string dependencies_node_name = GetAnfNodeKernelName(input);
      if (kernel_name_to_kernel_node_id_.find(dependencies_node_name) == kernel_name_to_kernel_node_id_.end()) {
        continue;
      }
      auto dependencies_node = kernel_node_list_[kernel_name_to_kernel_node_id_[dependencies_node_name]];
      if (dependencies_node->belong_graph_ == graph_id) {
        (void)dependencies_nodes.emplace_back(kernel_name_to_kernel_node_id_[dependencies_node_name]);
      }
    }
    (void)kernel_node_list_.emplace_back(
      std::make_shared<CudaGraphNodeInfo>(graph_node, parameter, dependencies_nodes, graph_id));
  }
}

std::tuple<CudaGraphInfoPtr, CudaGraphNodeInfoPtr, std::vector<CUgraphNode>> AkgCudaGraphManager::GetGraphAndNodeInfo(
  const std::string &kernel_name) {
  std::vector<CUgraphNode> dependent_nodes;
  auto graph_node_info = kernel_node_list_[kernel_name_to_kernel_node_id_[kernel_name]];
  (void)std::transform(graph_node_info->dependent_nodes_index_.cbegin(), graph_node_info->dependent_nodes_index_.cend(),
                       std::back_inserter(dependent_nodes),
                       [this](const size_t &index) { return kernel_node_list_[index]->graph_node_; });
  return std::make_tuple(graph_list_[graph_node_info->belong_graph_], graph_node_info, dependent_nodes);
}

bool AkgGpuCudaGraphKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs, void *stream_ptr) {
  const int BX = 0;
  const int BY = 1;
  const int BZ = 2;
  const int TX = 3;
  const int TY = 4;
  const int TZ = 5;
  if (stream_ptr == 0) {
    MS_LOG(ERROR) << "stream_ptr should not be nullptr. Kernel name: " << kernel_name_;
    return false;
  }
  if (kernel_pack_ == nullptr) {
    MS_LOG(ERROR) << "kernel pack should not be nullptr. Kernel name: " << kernel_name_;
    return false;
  }
  if (kernel_addr_ == nullptr) {
    checkCudaErrors(kernel_manager_->GetFunction(kernel_pack_, false, &thread_info_, &kernel_addr_));
  }
  std::vector<void *> runtimeargs;
  runtimeargs.reserve(inputs.size() + outputs.size() + workspace.size());
  (void)std::transform(std::begin(inputs), std::end(inputs), std::back_inserter(runtimeargs),
                       [](const AddressPtr &input) { return reinterpret_cast<void *>(&(input->addr)); });
  (void)std::transform(std::begin(outputs), std::end(outputs), std::back_inserter(runtimeargs),
                       [](const AddressPtr &output) { return reinterpret_cast<void *>(&(output->addr)); });
  if (!workspace.empty()) {
    (void)std::transform(std::begin(workspace), std::end(workspace), std::back_inserter(runtimeargs),
                         [](const AddressPtr &addr) { return reinterpret_cast<void *>(&(addr->addr)); });
  }
  auto [graph_info, graph_node_info, dependent_nodes_] = cuda_graph_manager_->GetGraphAndNodeInfo(kernel_name_);
  CUstream stream = reinterpret_cast<CUstream>(stream_ptr);
  if (!graph_info->is_build_) {
    (void)graph_info->stream_list_.emplace_back(stream);
    auto parameter = graph_node_info->parameter_;
    parameter.gridDimX = thread_info_[BX];
    parameter.gridDimY = thread_info_[BY];
    parameter.gridDimZ = thread_info_[BZ];
    parameter.blockDimX = thread_info_[TX];
    parameter.blockDimY = thread_info_[TY];
    parameter.blockDimZ = thread_info_[TZ];
    parameter.func = kernel_addr_;
    parameter.extra = NULL;
    parameter.sharedMemBytes = 0;
    parameter.kernelParams = reinterpret_cast<void **>(&runtimeargs[0]);
    checkCudaErrors(cuGraphAddKernelNode(&graph_node_info->graph_node_, graph_info->graph_, dependent_nodes_.data(),
                                         dependent_nodes_.size(), &parameter));
    graph_info->CudaGraphLaunch();
  } else {
    (void)graph_info->stream_list_.emplace_back(stream);
    auto parameter = graph_node_info->parameter_;
    parameter.kernelParams = reinterpret_cast<void **>(&runtimeargs[0]);
    checkCudaErrors(cuGraphKernelNodeSetParams(graph_node_info->graph_node_, &parameter));
    graph_info->CudaGraphLaunch();
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
