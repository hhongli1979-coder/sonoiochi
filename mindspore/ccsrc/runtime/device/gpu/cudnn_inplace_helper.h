/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_CUDNN_INPLACE_H_
#define MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_CUDNN_INPLACE_H_

#include <string>
#include <map>
#include <memory>
#include <utility>
#include "backend/session/anf_runtime_algorithm.h"
#include "runtime/device/kernel_runtime.h"
#include "runtime/device/kernel_runtime_manager.h"
#include "backend/optimizer/mem_reuse/mem_swap_manager.h"

namespace mindspore {
namespace device {
namespace gpu {
struct NodeInfo {
  uint32_t group_id_;
  std::string algo_;
  uint32_t inplace_output_index_;
  uint32_t aggregate_inplace_index_;
};

class CudnnInplaceHelper {
 public:
  CudnnInplaceHelper() = default;
  ~CudnnInplaceHelper() = default;

  void BuildCudnnInplaceGroupInfo(const session::KernelGraph *graph);
  bool IsInplaceNode(const AnfNodePtr &node, const std::string &type);
  uint32_t GroupId(const AnfNodePtr &node, const std::string &type);
  std::string Algo(const AnfNodePtr &node);
  AnfNodePtr Node(const uint32_t &group_id, const std::string &algo);
  uint32_t InplaceOutputIndex(const AnfNodePtr &node);
  uint32_t AggregateInputIndex(const AnfNodePtr &node);

 private:
  std::map<uint32_t, bool> is_alloc_inplace_res_;
  std::map<uint32_t, std::map<std::string, AnfNodePtr>> cudnn_inplace_group_info_;
  std::map<AnfNodePtr, std::map<std::string, NodeInfo>> cudnn_inplace_node_info_;
};

using CudnnInplaceHelperPtr = std::shared_ptr<CudnnInplaceHelper>;
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_CUDNN_INPLACE_H_
