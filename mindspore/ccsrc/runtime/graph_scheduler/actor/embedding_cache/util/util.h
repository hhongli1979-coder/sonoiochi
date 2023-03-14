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

#ifndef MINDSPORE_CCSRC_RUNTIME_GRAPH_SCHEDULER_ACTOR_EMBEDDING_CACHE_UTIL_UTIL_H_
#define MINDSPORE_CCSRC_RUNTIME_GRAPH_SCHEDULER_ACTOR_EMBEDDING_CACHE_UTIL_UTIL_H_

#include <string>
#include <vector>
#include <utility>
#include "runtime/hardware/device_context.h"
#include "runtime/graph_scheduler/actor/embedding_cache/rpc_operator/sender.h"
#include "runtime/graph_scheduler/actor/embedding_cache/rpc_operator/receiver.h"
#include "distributed/cluster/cluster_context.h"
#include "distributed/cluster/actor_route_table_proxy.h"
#include "ir/anf.h"

namespace mindspore {
namespace runtime {
using device::DeviceContext;
using distributed::cluster::ActorRouteTableProxy;
using distributed::cluster::ActorRouteTableProxyPtr;
using distributed::cluster::ClusterContext;
using distributed::cluster::topology::ComputeGraphNode;
using SendRecvPair = std::pair<SenderPtr, ReceiverPtr>;
using SendRecvPairList = std::vector<SendRecvPair>;

// One and two dimensional shape placeholder.
static const ShapeVector kOneDimensionalShape = {1};
static const ShapeVector kTwoDimensionalShape = {1, 1};

static constexpr size_t kInputIndexZero = 0;
static constexpr size_t kInputIndexOne = 1;
static constexpr size_t kInputIndexTwo = 2;

// Maximum number of threads for concurrent accelerated cache processing.
static constexpr size_t kMaxThreadNum = 16;
// Maximum number of feature ids processed per thread.
static constexpr size_t kMaxIdsPerThread = 10000;

struct ProcessRoleAndRank {
  // Process role, such as `MS_WORKER`, `MS_PSERVER`.
  std::string role_{""};
  // Process global rank id.
  uint32_t rank_id_{0};
};

// Create a new parameter node for graph.
ParameterPtr NewParameter(const KernelGraphPtr &graph, TypePtr type, const ShapeVector &shape);

// Create a new value node for graph.
ValueNodePtr NewValueNode(int64_t value, const DeviceContext *device_context, size_t stream_id);

// Infer shape for kernel, used in dynamic shape case.
bool InferOpShape(const CNodePtr &kernel);

// Generate unique inter process edge name, format:
// src role + src rank id -> dst role + dst rank id + embedding cache operation + parameter key.
std::string GenerateInterProcessEdge(const ProcessRoleAndRank &src, const ProcessRoleAndRank &dst,
                                     const std::string &cache_operation, int32_t param_key);

// Create route table proxy for rpc operator.
ActorRouteTableProxyPtr CreateRouteTableProxy();

// Create a sender and receiver pair,The sender and receiver are paired.
// When creating a sender, need to create and specify the receiver paired with it in advance.
SendRecvPair CreateSenderReceiverPair(uint32_t worker_rank, uint32_t server_rank, const std::string &cache_operation,
                                      int32_t param_key);

// Get cache operation service id which is used to decide which set of cache services to request.
// The server side executes the corresponding service according to this id.
int32_t GetCacheOpsServiceId(const std::string &cache_operation, int32_t param_key);

// Async copy host memory to device.
bool MemcpyHostToDeviceAsync(void *dst, const void *src, size_t size, const DeviceContext *device_context,
                             size_t stream_id);

// Async copy device memory to host.
bool MemcpyDeviceToHostAsync(void *dst, const void *src, size_t size, const DeviceContext *device_context,
                             size_t stream_id);
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_RUNTIME_GRAPH_SCHEDULER_ACTOR_EMBEDDING_CACHE_UTIL_UTIL_H_
