/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_MULTI_DEVICE_QUEUE_OP_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_MULTI_DEVICE_QUEUE_OP_H_

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "minddata/dataset/engine/datasetops/pipeline_op.h"
#include "minddata/dataset/engine/datasetops/repeat_op.h"
#include "minddata/dataset/engine/dataset_iterator.h"

#include "minddata/dataset/engine/perf/device_queue_tracing.h"
#include "minddata/dataset/util/status.h"
#ifdef ENABLE_DUMP_IR
#include "debug/rdr/running_data_recorder.h"
#include "minddata/dataset/util/rdr.h"
#endif

#ifdef ENABLE_TDTQUE
#include "minddata/dataset/util/queue.h"
#include "minddata/dataset/engine/tdt/tdt_plugin.h"
#endif
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_client_handle.h"

namespace mindspore {
namespace dataset {

class MultiDeviceQueueOp : public PipelineOp {
 public:
  static const uint32_t INVALID_HANDLE = 0xffffffffUL;
  static const uint32_t WAIT_TIME = 5;

  enum class DeviceType { Ascend = 0, GPU = 1, CPU = 2 };

  //  Name: constructor
  //  Description
  MultiDeviceQueueOp(std::vector<std::string> channel_names, std::vector<DeviceType> device_types,
                     std::vector<int32_t> device_ids, int32_t prefetch_size, bool send_epoch_end, int32_t total_batch);

  //  Name: destructor
  //  Description
  ~MultiDeviceQueueOp() = default;

  /// \brief Getter function
  /// \return connector size of current op
  int32_t ConnectorSize() const { return ChildOpConnectorSize(); }

  const int32_t get_prefetch_size() { return prefetch_size_; }

  void StopSend() { stop_send_ = true; }

  void ContinueSend() {
    MS_LOG(INFO) << "continue send at the beginning of the epoch";
    stop_send_ = false;
  }

  void StopWaiting() { ascend_keep_waiting_ = false; }

  // Name: Print()
  // Description: A function that prints info about the node
  void Print(std::ostream &out,              // In: The output stream to print to
             bool show_all) const override;  // In: T/F if it should print everything

  // Provide stream operator for displaying it
  friend std::ostream &operator<<(std::ostream &out, const MultiDeviceQueueOp &to) {
    to.Print(out, false);
    return out;
  }

  Status operator()() override;

  // Record the pipeline profiling info
  void ProfilingRecorder(bool isProfilingEnable, std::shared_ptr<DeviceQueueTracing> profiling_node, int64_t send_batch,
                         int32_t tdt_cost, uint64_t *batch_start_time, uint64_t *end_time, int32_t connector_capacity,
                         int32_t connector_size);

  // Op name getter
  // @return Name of the current Op
  std::string Name() const override { return kMultiDeviceQueueOp; }

 private:
  // Name: FilterMetadata;
  // Description: Auto filter metadata column of a TensorRow before sending to devices.
  Status FilterMetadata(TensorRow *row);

  //  Name: checkExceptions;
  //  Description: Check whether the TensorRow meets the condition for performing MultiDeviceQueueOp
  Status CheckExceptions(const TensorRow &row) const;

  // Computing the assignment of the column names to devices map.
  // @return - Status
  Status ComputeDeviceColIdMap(std::map<int32_t, std::vector<int32_t>> *output_map);

  void WaitContinueSignal() const;
  Status SendDataToServer();
  Status WorkerSendRowToTdt();
  bool ascend_keep_waiting_;
  std::vector<std::shared_ptr<MDQClientHandle>> client_handles_;
  std::unique_ptr<ChildIterator> child_iterator_;  //
  std::vector<std::string> channel_names_;         //
  std::vector<DeviceType> device_types_;           // all will be 'ascend for now
  const std::vector<int32_t> device_ids_;          //
  const int32_t prefetch_size_;                    // needed once
  const bool send_epoch_end_;                      // same among all
  bool stop_send_;                                 // stop sending stuff to queue
  int32_t total_batch_;                            // will remain same in all ops
  bool send_finished_;                             // a flag to show if we have sent everything to the queue
#ifdef ENABLE_DUMP_IR
  std::shared_ptr<MDChannelInfo> md_channel_info_;
#endif

  std::unique_ptr<Queue<std::tuple<size_t, std::shared_ptr<TensorRow>>>>
    workers_info_queue_;  // queue containing data for worker threads (device_index, tensorRow)
#ifdef ENABLE_TDTQUE
  std::vector<std::shared_ptr<TdtPlugin>> tdtInstancePtrs_;  //
#endif
  bool first_push_flag_;  // default: false, when first push, it will be true
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_MULTI_DEVICE_QUEUE_OP_H_
