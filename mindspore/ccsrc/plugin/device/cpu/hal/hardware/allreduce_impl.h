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

#ifndef MINDSPORE_CCSRC_RUNTIME_HARDWARE_CPU_ALLREDUCE_IMPL_H_
#define MINDSPORE_CCSRC_RUNTIME_HARDWARE_CPU_ALLREDUCE_IMPL_H_

#include <string>
#include "plugin/device/cpu/hal/hardware/ms_collective_topo.h"
#include "distributed/cluster/cluster_context.h"

namespace mindspore {
namespace device {
namespace cpu {
class AllReduceLauncher {
 public:
  AllReduceLauncher(std::shared_ptr<TopologyNode> topo_node) : node_(topo_node){};
  ~AllReduceLauncher() = default;

  bool Initialize();
  bool Finalize();

  bool Execute(const void *input_data, void *const output_data, size_t data_size) const;

  AllReduceLauncher(const AllReduceLauncher &) = delete;
  AllReduceLauncher &operator=(const AllReduceLauncher &) = delete;

 private:
  size_t rank_id_{0};
  size_t rank_size_{0};
  std::string node_role_{distributed::kEnvRoleOfWorker};

  std::shared_ptr<TopologyNode> node_;

  bool RingAllReduce(const void *input_data, void *const output_data, size_t data_size) const;
  bool ReduceBroadcastAllReduce(const void *input_data, void *const output_data, size_t data_size) const;
};
}  // namespace cpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_HARDWARE_CPU_ALLREDUCE_IMPL_H_
