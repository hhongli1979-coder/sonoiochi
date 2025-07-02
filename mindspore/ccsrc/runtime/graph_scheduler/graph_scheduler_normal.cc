/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include <queue>
#include <vector>
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "mindspore/ops/op_def/math_op_name.h"
#include "mindspore/core/mindrt/include/thread/threadpool.h"
#include "runtime/graph_scheduler/scheduler_helper.h"
#include "runtime/graph_scheduler/actor/memory_manager_actor.h"
#include "runtime/graph_scheduler/actor/kernel_async_launch_actor.h"
#include "runtime/graph_scheduler/actor/kernel_async_infer_actor.h"
#include "runtime/graph_scheduler/actor/kernel_async_resize_actor.h"
#include "runtime/graph_scheduler/actor/debug_actor.h"
#include "runtime/graph_scheduler/actor/profiler_actor.h"
#include "runtime/graph_scheduler/actor/recorder_actor.h"
#include "runtime/graph_scheduler/optimizer/optimizer.h"
#include "runtime/graph_scheduler/optimizer/kernel_infer_resize_actor_insert.h"
#include "runtime/graph_scheduler/optimizer/memory_actor_insert.h"
#include "runtime/graph_scheduler/optimizer/invalid_data_arrow_elimination.h"
#include "runtime/graph_scheduler/optimizer/batch_data_arrow_fusion.h"
#include "runtime/graph_scheduler/optimizer/multi_actor_fusion.h"
#include "runtime/graph_scheduler/parameter_store.h"
#include "runtime/graph_scheduler/graph_parameter_store.h"
#include "runtime/graph_scheduler/graph_scheduler.h"
#include "runtime/graph_scheduler/graph_capture/graph_capture_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "include/common/runtime_conf/runtime_conf.h"
#include "include/common/runtime_conf/thread_bind_core.h"
#include "runtime/pipeline/pipeline.h"
#include "runtime/graph_scheduler/pipeline/runtime_pipeline.h"
#include "debug/profiler/profiler.h"
#include "actor/actormgr.h"
#include "async/async.h"
#include "common/device_address.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/parallel_context.h"
#include "include/backend/optimizer/helper.h"
#include "utils/anf_utils.h"
#include "include/common/utils/config_manager.h"
#include "utils/log_adapter.h"
#include "include/common/utils/convert_utils.h"
#include "utils/ms_context.h"
#include "utils/profile.h"
#include "utils/phase.h"
#include "common/common_utils.h"
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "include/backend/distributed/cluster/topology/compute_graph_node.h"
#endif
#include "include/backend/debug/data_dump/dump_json_parser.h"
#ifdef ENABLE_DUMP_IR
#include "include/common/debug/rdr/recorder_manager.h"
#endif
#ifdef ENABLE_DEBUGGER
#include "include/backend/debug/debugger/debugger.h"
#endif
#include "debug/checksum/checksum_mgr.h"
#include "debug/profiler/profiling.h"
#include "include/common/debug/common.h"
#include "include/backend/distributed/recovery/recovery_context.h"
#include "include/backend/distributed/collective/collective_manager.h"
#if defined(__linux__) && defined(WITH_BACKEND)
#include "include/backend/distributed/cluster/cluster_context.h"
#else
#include "include/backend/distributed/cluster/dummy_cluster_context.h"
#endif
#include "abstract/ops/primitive_infer_map.h"
#include "utils/file_utils.h"

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "utils/numa_interface.h"
#endif

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "include/common/utils/signal_util.h"
#endif

#ifdef ENABLE_RPC_ACTOR
#include "runtime/graph_scheduler/embedding_cache_scheduler.h"
#include "runtime/graph_scheduler/actor/rpc/mux_send_actor.h"
#include "runtime/graph_scheduler/actor/rpc/mux_recv_actor.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_d.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_u.h"
#endif

namespace mindspore {
namespace runtime {
namespace {
static constexpr size_t kAsyncLaunchThreadNum = 1;
static constexpr size_t kMultiPipelineThreadNum = 3;

static const size_t kBindCoreThreadStep = 20;
}  // namespace

#if defined(__linux__)
void GraphScheduler::GetRuntimeThreadIds(ActorThreadPool *thread_pool, std::vector<pthread_t> *threads) const {
  MS_EXCEPTION_IF_NULL(thread_pool);
  MS_EXCEPTION_IF_NULL(threads);
  auto ret = thread_pool->GetActorWorkerThreads(threads);
  if (ret != THREAD_OK) {
    MS_LOG(EXCEPTION) << "Get actor worker thread ids failed.";
  }

  if (threads->size() == default_actor_thread_num_) {
    return;
  }

  if (EnableRuntimePipeline() && EnableRuntimeNewPipeline()) {
    if (default_actor_thread_num_ > kMultiPipelineThreadNum) {
      const auto &infer_worker = RuntimePipeline::GetInstance().infer_queue()->worker();
      MS_EXCEPTION_IF_NULL(infer_worker);
      threads->push_back(infer_worker->native_handle());

      const auto &resize_worker = RuntimePipeline::GetInstance().resize_queue()->worker();
      MS_EXCEPTION_IF_NULL(resize_worker);
      threads->push_back(resize_worker->native_handle());

      const auto &launch_worker = RuntimePipeline::GetInstance().launch_queue()->worker();
      MS_EXCEPTION_IF_NULL(launch_worker);
      threads->push_back(launch_worker->native_handle());
    } else if (default_actor_thread_num_ > kAsyncLaunchThreadNum) {
      const auto &launch_worker = RuntimePipeline::GetInstance().launch_queue()->worker();
      MS_EXCEPTION_IF_NULL(launch_worker);
      threads->push_back(launch_worker->native_handle());
    }
  }
  if (threads->size() != default_actor_thread_num_) {
    MS_LOG(EXCEPTION) << "Get invalid total thread number, expected: " << default_actor_thread_num_
                      << ", but got: " << threads->size();
  }
}

void GraphScheduler::BindCoreForRuntimeThread(ActorThreadPool *thread_pool) const {
  static bool is_bind_core_ = false;
  if (is_bind_core_) {
    return;
  }
  auto &bind_core_manager = runtime::ThreadBindCore::GetInstance();
  if (!bind_core_manager.is_enable_thread_bind_core_) {
    return;
  }

  const auto &cpu_list = bind_core_manager.get_thread_bind_core_list(runtime::kBindCoreModule::kRUNTIME);
  if (cpu_list.empty()) {
    MS_LOG(WARNING) << "Failed to bind thread core as no available core assigned to Runtime actor thread.";
  } else {
    std::vector<pthread_t> threads;
    GetRuntimeThreadIds(thread_pool, &threads);
    const auto &actor_thread_fix_bind =
      common::GetConfigValue(common::kRuntimeConf, common::kRuntimeActorThreadFixBind);
    thread_pool->APIThreadPoolSetAffinity(threads, cpu_list, actor_thread_fix_bind);
  }
  is_bind_core_ = true;
}
#endif

void GraphScheduler::SetActorExecutionStrategy(ActorSet *const actor_set, GraphExecutionStrategy strategy,
                                               double execution_time) const {
  MS_EXCEPTION_IF_NULL(actor_set);
  ++actor_set->execution_count_;
  MS_LOG(INFO) << actor_set->name_ << " execution count: " << actor_set->execution_count_
               << ", execution time: " << execution_time
               << " ms in multi thread or not: " << actor_set->is_multi_thread_execution_ << ".";
  MS_VLOG(VL_RUNTIME_FRAMEWORK_PRINT_PROF)
    << actor_set->name_ << " execution count: " << actor_set->execution_count_ << ", execution time: " << execution_time
    << " ms in multi thread or not: " << actor_set->is_multi_thread_execution_ << ".";

  MS_EXCEPTION_IF_NULL(ActorMgr::GetActorMgrRef());
  auto thread_pool = ActorMgr::GetActorMgrRef()->GetActorThreadPool();
  MS_EXCEPTION_IF_NULL(thread_pool);
  if (actor_set->execution_count_ == kBindCoreThreadStep) {
#if defined(__linux__)
    static bool bind_core_flag = false;
    static bool env_runtime_reserved_empty = common::GetEnv("CONFIG_BIND_RUNTIME_LIST").empty();
    if (!env_runtime_reserved_empty && bind_core_flag == false) {
      std::vector<pthread_t> threads;
      GetRuntimeThreadIds(thread_pool, &threads);
      thread_pool->ThreadPoolSetAffinity(threads);
      bind_core_flag = true;
    }

    BindCoreForRuntimeThread(thread_pool);
#endif
  }

  if (!CheckSingleThreadRunningCondition(actor_set, strategy)) {
    return;
  }

  // When the constraint condition of single thread execution is met,
  // if the actor threads num are less than or equal to 1, it will be run in sync mode.
  if (thread_pool->GetActorThreadNum() <= 1) {
    actor_set->is_multi_thread_execution_ = false;
    return;
  }

  if ((actor_set->is_multi_thread_execution_) &&
      (actor_set->execution_count_ >= ActorDispatcher::kMultiThreadExecutionCountBegin) &&
      (actor_set->execution_count_ <= ActorDispatcher::kMultiThreadExecutionCountEnd)) {
    actor_set->multi_thread_execution_time_ += execution_time;
    if (actor_set->execution_count_ == ActorDispatcher::kMultiThreadExecutionCountEnd) {
      actor_set->multi_thread_execution_time_ /=
        ((ActorDispatcher::kMultiThreadExecutionCountEnd - ActorDispatcher::kMultiThreadExecutionCountBegin) + 1);
      actor_set->is_multi_thread_execution_ = false;
    }
    return;
  }

  if ((!actor_set->is_multi_thread_execution_) &&
      (actor_set->execution_count_ >= ActorDispatcher::kSingleThreadExecutionCountBegin) &&
      (actor_set->execution_count_ <= ActorDispatcher::kSingleThreadExecutionCountEnd)) {
    actor_set->single_thread_execution_time_ += execution_time;
    if (actor_set->execution_count_ == ActorDispatcher::kSingleThreadExecutionCountEnd) {
      actor_set->single_thread_execution_time_ /=
        (ActorDispatcher::kSingleThreadExecutionCountEnd - ActorDispatcher::kSingleThreadExecutionCountBegin + 1);
      actor_set->is_multi_thread_execution_ =
        (actor_set->multi_thread_execution_time_ <= actor_set->single_thread_execution_time_) ? true : false;
      MS_LOG(INFO) << "Multi thread execution time cost: " << actor_set->multi_thread_execution_time_
                   << " ms, single thread execution time cost: " << actor_set->single_thread_execution_time_
                   << " ms, decide to use multi thread execution or not: " << actor_set->is_multi_thread_execution_
                   << ".";
    }
    return;
  }
}
}  // namespace runtime
}  // namespace mindspore
