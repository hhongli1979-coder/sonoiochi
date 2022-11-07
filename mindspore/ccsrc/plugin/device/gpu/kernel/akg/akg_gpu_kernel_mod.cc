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

}  // namespace
using std::fstream;
using std::string;
using std::vector;

const int MAX_REGISTER_PER_THREAD_BLOCK = 65536;
const int REGISTER_UNIT_IN_WARP = 256;
const int WARP_SIZE = 32;
const int WARP_ALLOC_GRAN = 4;
const int OFFSET = 10000;

AkgGpuKernelManagerPtr AkgGpuKernelMod::kernel_manager_ = std::make_shared<AkgGpuKernelManager>();
AkgGpuKernelManagerPtr AkgGpuCudaGraphKernelMod::kernel_manager_ = std::make_shared<AkgGpuKernelManager>();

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
  thread_info->emplace_back(js["blockIdx.x"]);
  thread_info->emplace_back(js["blockIdx.y"]);
  thread_info->emplace_back(js["blockIdx.z"]);
  thread_info->emplace_back(js["threadIdx.x"]);
  thread_info->emplace_back(js["threadIdx.y"]);
  thread_info->emplace_back(js["threadIdx.z"]);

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

void CudaGraphInfo::CudaGraphLaunch(CUstream stream) {
  if (!is_build_) {
    checkCudaErrors(cuGraphInstantiate_v2(&graph_exec_, graph_, NULL, NULL, 0));
  }
  checkCudaErrors(cuGraphLaunch(graph_exec_, stream));
}

void AkgGpuCudaGraphKernelMod::init(const std::vector<AnfNodePtr> &nodes, const FuncGraphPtr &fun_graph,
                                    const std::vector<std::array<std::vector<size_t>, 3>> &list,
                                    const std::vector<size_t> &workspace_list,
                                    const std::map<std::pair<std::string, int>, int> &input_map,
                                    const std::map<std::pair<std::string, int>, int> &output_map) {
  std::map<std::pair<std::string, int>, int> graph_node_map;
  graph_info_ = std::make_shared<CudaGraphInfo>();
  cuGraphCreate(&graph_info_->graph_, 0);
  auto mng_sub = fun_graph->manager();
  if (mng_sub == nullptr) {
    mng_sub = Manage(fun_graph, false);
    fun_graph->set_manager(mng_sub);
  }
  for (size_t i = 0; i < nodes.size(); i++) {
    auto &kernel_node = nodes[i];
    auto users = mng_sub->node_users()[kernel_node];
    auto [input_size_list, output_size_list, workspace_size_list] = list[i];
    std::vector<int> offset_input_list, offset_output_list, offset_workspace_list;

    CUfunction kernel_addr = nullptr;
    CUgraphNode graph_node = nullptr;
    CUDA_KERNEL_NODE_PARAMS parameter = {};
    std::vector<size_t> dependencies_nodes;
    std::string node_name = kernel_node->fullname_with_scope();
    auto &inputs = kernel_node->cast<CNodePtr>()->inputs();
    << workspace_size_list.size();
    std::map<int, int> is_a_output;
    for (auto &[output_node, index] : output_map) {
      if (output_node.first == kernel_node->fullname_with_scope()) {
        offset_output_list.push_back(-SizeToInt(index) - 1);
        is_a_output[output_node.second] = -SizeToInt(index) - 1;
      }
    }
    for (auto [anfNode, index] : users) {
      if (!common::AnfAlgo::IsGraphKernel(anfNode)) {
        continue;
      }
      auto node_pair = std::make_pair(anfNode->fullname_with_scope(), IntToSize(index));
      if (is_a_output.count(index)) {
        graph_node_map[node_pair] = is_a_output[index];
      } else if (!graph_node_map.count(node_pair)) {
        graph_node_map[node_pair] = workspace_list.size();
        offset_output_list.push_back(workspace_list.size());
        workspace_list.emplace_back(output_size_list[0]);
        is_a_output[index] = graph_node_map[node_pair];
      }
    }
    for (auto workspace_size : workspace_size_list) {
      offset_workspace_list.emplace_back(SizeToInt(workspace_list.size()));
      workspace_list.emplace_back(workspace_size);
    }
    for (size_t j = 1; j < inputs.size(); j++) {
      auto input = inputs[j];
      auto input_pair = std::make_pair(kernel_node->fullname_with_scope(), SizeToInt(i));
      if (input_map.find(input_pair) == input_map.end()) {
        if (graph_node_map[input_pair] < 0) {
          offset_input_list.emplace_back(-graph_node_map[input_pair] - 1 + OFFSET);
        } else {
          offset_input_list.emplace_back(graph_node_map[input_pair]);
        }
      } else {
        offset_input_list.emplace_back(-(input_map[input_pair] + 1));
      }
      std::string dependencies_node_name = input->fullname_with_scope();
      if (node_name_to_graph_node_index_.find(dependencies_node_name) == node_name_to_graph_node_index_.end()) {
        continue;
      }
      auto dependencies_node_index = node_name_to_graph_node_index_[dependencies_node_name];
      dependencies_nodes.emplace_back(dependencies_node_index);
    }
    node_name_to_graph_node_index_[node_name] = kernel_node_list_.size();
    kernel_node_list_.emplace_back(std::make_shared<CudaGraphNodeInfo>(
      graph_node, parameter, dependencies_nodes, offset_input_list, offset_output_list, offset_workspace_list));
    kernel_addr_list_.emplace_back(kernel_addr);
  }
}

std::pair<CudaGraphNodeInfoPtr, std::vector<CUgraphNode>> AkgGpuCudaGraphKernelMod::GetGraphAndNodeInfo(size_t index) {
  std::vector<CUgraphNode> dependencies_nodes;
  auto graph_node_info = kernel_node_list_[index];
  dependencies_nodes.reserve(graph_node_info->dependencies_nodes_index_.size());
  std::transform(graph_node_info->dependencies_nodes_index_.cbegin(), graph_node_info->dependencies_nodes_index_.cend(),
                 std::back_inserter(dependencies_nodes),
                 [this](const size_t &index) { return kernel_node_list_[index]->graph_node_; });
  return std::make_pair(graph_node_info, dependencies_nodes);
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
  for (size_t i = 0; i < kernel_node_list_.size(); i++) {
    auto kernel_pack = kernel_pack_list_[i];
    auto &kernel_addr = kernel_addr_list_[i];
    std::vector<uint32_t> thread_info;
    if (kernel_pack == nullptr) {
      MS_LOG(ERROR) << "kernel pack should not be nullptr. Kernel name: " << kernel_name_;
      return false;
    }
    if (kernel_addr == nullptr) {
      checkCudaErrors(kernel_manager_->GetFunction(kernel_pack, false, &thread_info, &kernel_addr));
    }
    std::vector<void *> runtimeargs;
    runtimeargs.reserve(kernel_node_list_[i]->offset_input_list_.size() +
                        kernel_node_list_[i]->offset_output_list_.size() +
                        kernel_node_list_[i]->offset_workspace_list_.size());
    (void)std::transform(std::begin(kernel_node_list_[i]->offset_input_list_),
                         std::end(kernel_node_list_[i]->offset_input_list_), std::back_inserter(runtimeargs),
                         [&workspace, &inputs, &outputs](const int &index) {
                           return index >= 0 ? (index >= N ? reinterpret_cast<void *>(&(outputs[index - N]->addr))
                                                           : reinterpret_cast<void *>(&(workspace[index]->addr)))
                                             : reinterpret_cast<void *>(&(inputs[-index - 1]->addr));
                         });
    (void)std::transform(std::begin(kernel_node_list_[i]->offset_output_list_),
                         std::end(kernel_node_list_[i]->offset_output_list_), std::back_inserter(runtimeargs),
                         [&workspace, &outputs](const int &index) {
                           return index >= 0 ? reinterpret_cast<void *>(&(workspace[index]->addr))
                                             : reinterpret_cast<void *>(&(outputs[-index - 1]->addr));
                         });

    if (!workspace.empty()) {
      (void)std::transform(
        std::begin(kernel_node_list_[i]->offset_workspace_list_),
        std::end(kernel_node_list_[i]->offset_workspace_list_), std::back_inserter(runtimeargs),
        [&workspace](const int &index) { return reinterpret_cast<void *>(&(workspace[index]->addr)); });
    }

    auto [graph_node_info, dependencies_nodes_] = GetGraphAndNodeInfo(i);

    if (!graph_info_->is_build_) {
      auto &parameter = graph_node_info->parameter_;
      parameter.gridDimX = thread_info[BX];
      parameter.gridDimY = thread_info[BY];
      parameter.gridDimZ = thread_info[BZ];
      parameter.blockDimX = thread_info[TX];
      parameter.blockDimY = thread_info[TY];
      parameter.blockDimZ = thread_info[TZ];
      parameter.func = kernel_addr;
      parameter.extra = NULL;
      parameter.sharedMemBytes = 0;
      parameter.kernelParams = reinterpret_cast<void **>(&runtimeargs[0]);
      checkCudaErrors(cuGraphAddKernelNode(&graph_node_info->graph_node_, graph_info_->graph_,
                                           dependencies_nodes_.data(), dependencies_nodes_.size(), &parameter));
    } else {
      auto &parameter = graph_node_info->parameter_;
      if (parameter.kernelParams != reinterpret_cast<void **>(&runtimeargs[0])) {
        parameter.kernelParams = reinterpret_cast<void **>(&runtimeargs[0]);
        checkCudaErrors(
          cuGraphExecKernelNodeSetParams(graph_info_->graph_exec_, graph_node_info->graph_node_, &parameter));
      }
    }
  }
  graph_info_->CudaGraphLaunch(reinterpret_cast<CUstream>(stream_ptr));
  return true;
}
}  // namespace kernel
}  // namespace mindspore
