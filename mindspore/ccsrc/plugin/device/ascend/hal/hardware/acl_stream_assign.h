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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ACL_STREAM_ASSIGN_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ACL_STREAM_ASSIGN_H_

#include <functional>
#include <unordered_map>
#include <map>
#include <set>
#include <string>
#include <queue>
#include <vector>
#include <memory>
#include <pthread.h>
#include <unordered_set>
#include <utility>
#include "include/backend/kernel_graph.h"
#include "include/common/utils/contract.h"

namespace mindspore {
namespace device {
namespace ascend {
struct NodeExecInfo {
  CNodePtr node;
  uint32_t stream_id;
  size_t execution_order_index;
};
using NodeExecInfoPtr = std::shared_ptr<NodeExecInfo>;

struct NodeIoExecInfo {
  NodeExecInfoPtr node_exec_info;
  std::vector<NodeExecInfoPtr> inputs;
  std::vector<NodeExecInfoPtr> outputs;
};
using NodeIoExecInfoPtr = std::shared_ptr<NodeIoExecInfo>;

void *stream_callback_thread_func(void *data);

struct CallbackThread {
  ~CallbackThread() { cancel(); }

  // pthread_cancel may cause bug now, so just set flag to false.
  void cancel() {
    if (flag_.load()) {
      flag_.store(false);
    }
  }

  int create() {
    flag_.store(true);
    return pthread_create(&thread_, nullptr, &stream_callback_thread_func, this);
  }

  pthread_t thread_;
  std::atomic_bool flag_{true};
  int32_t default_timeout_{100};
};
using CallbackThreadPtr = std::shared_ptr<CallbackThread>;

class AclStreamAssign {
 public:
  static AclStreamAssign &GetInstance() {
    static AclStreamAssign instance;  // Guaranteed to be destroyed.
    return instance;
  }

  AclStreamAssign(const AclStreamAssign &) = delete;
  AclStreamAssign &operator=(const AclStreamAssign &) = delete;

  void AssignStream(const NotNull<KernelGraphPtr> &kernel_graph) const;

 private:
  AclStreamAssign() = default;
  ~AclStreamAssign() = default;

  void GenKernelIoExecInfoMap(const NotNull<KernelGraphPtr> &kernel_graph,
                              mindspore::HashMap<CNodePtr, NodeIoExecInfoPtr> *kernel_io_exec_info_map) const;

  void UpdateEventsToExecutionOrder(
    const NotNull<KernelGraphPtr> &kernel_graph,
    const mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> &send_after_node,
    const mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> &recv_before_node) const;

  void GenEventsForParallelOp(const NotNull<KernelGraphPtr> &kernel_graph,
                              mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                              mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv) const;

  void InsertEventForNonTaskSink(const NotNull<KernelGraphPtr> &kernel_graph) const;

  void InsertEventsForInputs(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &kernel,
                             const NodeIoExecInfoPtr &io_exec_info,
                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                             mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv) const;

  void InsertEventsForOutputs(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &kernel,
                              const NodeIoExecInfoPtr &io_exec_info,
                              mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                              mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv) const;

  void InsertEvents(const NotNull<KernelGraphPtr> &kernel_graph, const CNodePtr &parallel_cnode,
                    const AnfNodePtr &node_before_send,
                    mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_send,
                    mindspore::HashMap<AnfNodePtr, std::vector<CNodePtr>> *kernel_recv,
                    const AnfNodePtr &node_after_recv) const;
  void InsertCrossStreamNodePair(const NotNull<KernelGraphPtr> &kernel_graph, const AnfNodePtr &from_node,
                                 const NodeIoExecInfoPtr &io_exec_info, const AnfNodePtr &to_node) const;

  CNodePtr CreateSendApplyKernel(const NotNull<KernelGraphPtr> &graph_ptr, uint32_t event_id, uint32_t stream_id) const;

  CNodePtr CreateRecvApplyKernel(const NotNull<KernelGraphPtr> &graph_ptr, uint32_t event_id, uint32_t stream_id) const;

  CNodePtr CreateCallbackApplyKernel(const NotNull<KernelGraphPtr> &graph_ptr, uint32_t stream_id) const;

  void RegisterCallbackThread(const uint32_t stream_id);

  mindspore::HashMap<uint32_t, CallbackThreadPtr> stream_call_backs_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_HARDWARE_ACL_STREAM_ASSIGN_H_
