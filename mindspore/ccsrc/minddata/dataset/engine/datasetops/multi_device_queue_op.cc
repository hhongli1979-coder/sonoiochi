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

#include "minddata/dataset/engine/datasetops/multi_device_queue_op.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <unordered_map>

#include "minddata/dataset/engine/dataset_iterator.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_server.h"

#include "minddata/dataset/util/status.h"
#include "minddata/dataset/util/task_manager.h"

namespace mindspore {
namespace dataset {
MultiDeviceQueueOp::MultiDeviceQueueOp(std::vector<std::string> channel_names, std::vector<DeviceType> device_types,
                                       std::vector<int32_t> device_ids, int32_t prefetch_size, bool send_epoch_end,
                                       int32_t total_batch)
    : PipelineOp(1),
      channel_names_(channel_names),
      device_types_(device_types),
      device_ids_(device_ids),
      prefetch_size_(prefetch_size),
      send_epoch_end_(send_epoch_end),
      total_batch_(total_batch),
      stop_send_(false),
      send_finished_(false),
      first_push_flag_(false) {
  ascend_keep_waiting_ = true;

  // Set executable's permission.
  Status rc = MDQClientHandle::prepare_clients();
  if (rc.IsError()) {
    MS_LOG(ERROR) << "MDQ client code permission cannot be set.";
    MS_LOG(ERROR) << rc;
    return;
  }

  // Build clients
  for (auto i = 0; i < device_ids.size(); i++) {
    auto handle =
      std::make_shared<MDQClientHandle>(device_ids[i], channel_names[i], "127.0.0.1", 50053, send_epoch_end_);
    client_handles_.push_back(handle);
  }
#ifdef ENABLE_DUMP_IR
  std::transform(channel_names_.begin(), channel_names_.end(), std::back_inserter(md_channels_info_),
                 [](const auto &channel_name) { return std::make_shared<MDChannelInfo>(channel_name); });
#endif
}

MultiDeviceQueueOp::~MultiDeviceQueueOp() {
#ifdef ENABLE_DUMP_IR
  if (!send_finished_) {
    for (auto const &md_channel_info : md_channels_info_) {
      std::string rdr_msg = md_channel_info->ToString();
      if (!rdr_msg.empty()) {
        MS_LOG(WARNING) << rdr_msg;
      }
    }
  }
#endif
}

Status MultiDeviceQueueOp::FilterMetadata(TensorRow *row) {
  std::unordered_map<std::string, int32_t> current_name_id_map = child_[0]->column_name_id_map();
  TensorRow output;
  TensorRow tmp = *row;
  std::vector<size_t> to_keep_indices;
  for (auto column : current_name_id_map) {
    std::string column_name = column.first;
    // Need to filter meta column start with kDftMetaColumnPrefix
    size_t pos = column_name.find(kDftMetaColumnPrefix);
    if (pos != std::string::npos && pos == 0) {
      continue;
    }
    to_keep_indices.push_back(column.second);
  }
  if (to_keep_indices.size() == 0) {
    std::string err_msg = "No effective column found, maybe all columns are meta columns and will be filtered. ";
    err_msg += "If you want to output meta column, then rename column name to a new one which does not start with ";
    err_msg += "\"" + std::string(kDftMetaColumnPrefix) + "\"";
    RETURN_STATUS_UNEXPECTED(err_msg);
  }
  std::sort(to_keep_indices.begin(), to_keep_indices.end());
  (void)std::transform(to_keep_indices.begin(), to_keep_indices.end(), std::back_inserter(output),
                       [&tmp](const auto &it) { return std::move(tmp[it]); });
  *row = std::move(output);
  return Status::OK();
}

Status MultiDeviceQueueOp::CheckExceptions(const TensorRow &row) const {
  // this method checks if the row meets the conditions to be sent to TDT
  for (const auto &item : row) {
    CHECK_FAIL_RETURN_UNEXPECTED(item->type().IsNumeric(), "Invalid data, cannot send string tensor to device.");
    CHECK_FAIL_RETURN_UNEXPECTED(item->HasData(), "Invalid data, cannot send tensor with no data to device.");
  }
  return Status::OK();
}

Status MultiDeviceQueueOp::operator()() {
  TaskManager::FindMe()->Post();
  child_iterator_ = std::make_unique<ChildIterator>(this, 0, 0);
#ifdef ENABLE_DUMP_IR
  const auto &null_info_it = std::find_if(md_channels_info_.begin(), md_channels_info_.end(),
                                          [](const auto &md_channel_info_) { return md_channel_info_ == nullptr; });
  if (null_info_it != md_channels_info_.end()) {
    return Status(StatusCode::kMDUnexpectedError, __LINE__, __FILE__, "[Internal ERROR] RDR module init failed.");
  }
#endif

  // Build the server
  MultiDeviceQueueServer::Builder builder;
  builder.SetPort(50053).SetNumWorkers(device_ids_.size() * 2).SetSharedMemorySizeInGB(4).SetDeviceIds(device_ids_);
  RETURN_IF_NOT_OK(builder.Build());
  // Start the server
  MultiDeviceQueueServer &server = MultiDeviceQueueServer::GetInstance();
  RETURN_IF_NOT_OK(server.Run());

  // Start clients
  for (const auto &handle : client_handles_) {
    RETURN_IF_NOT_OK(handle->Start());
  }
  RETURN_IF_NOT_OK(SendDataToServer());

  return Status::OK();
}

// Compute the column map and save it into our own column name map
// We cannot use the super class ComputeColMap here because we're making a modification of the
// map from the child map.
// output_map: a map of device_id --> [column_id1, column_id2, ...]
// so that at RunTime, we can quickly access/create the row for each device
Status MultiDeviceQueueOp::ComputeDeviceColIdMap(std::map<int32_t, std::vector<int32_t>> *output_map) {
  int32_t i = 0;
  for (const auto &device_id : device_ids_) {
    (*output_map)[device_id] = {i, static_cast<int32_t>(i + device_ids_.size())};
    i++;
  }
  return Status::OK();
}

Status MultiDeviceQueueOp::SendDataToServer() {
  MS_LOG(INFO) << "MultiDeviceQueueOp: sending data to server.";
  int64_t send_batch = 0;
  bool is_break_loop = false;

  std::map<int32_t, std::vector<int32_t>> device_id_columns_ids_map;
  RETURN_IF_NOT_OK(ComputeDeviceColIdMap(&device_id_columns_ids_map));

#ifdef ENABLE_DUMP_IR
  for (auto const &md_channel_info : md_channels_info_) {
    md_channel_info->RecordBatchQueue(ChildOpConnectorSize());
    md_channel_info->RecordPreprocessBatch(0);
  }
#endif

  TensorRow curr_row;
  RETURN_IF_NOT_OK(child_iterator_->FetchNextTensorRow(&curr_row));

  MultiDeviceQueueServer &server = MultiDeviceQueueServer::GetInstance();

  while (!curr_row.eof() && !is_break_loop) {
    while (!curr_row.eoe()) {
      MS_LOG(INFO) << "Sending a new row" << curr_row;
      RETURN_IF_NOT_OK(FilterMetadata(&curr_row));
      RETURN_IF_NOT_OK(CheckExceptions(curr_row));
      WaitContinueSignal();
#ifdef ENABLE_DUMP_IR
      for (auto const &md_channel_info : md_channels_info_) {
        md_channel_info->RecordBatchQueue(ChildOpConnectorSize());
        md_channel_info->RecordPreprocessBatch(send_batch);
        md_channel_info->RecordPushStartTime();
      }
#endif

      // idx helps us find the right channel_name, device_id, and column_names
      for (size_t idx = 0; idx < channel_names_.size(); idx++) {
        // create the new split row
        std::shared_ptr<TensorRow> split_row = std::make_shared<TensorRow>();
        int32_t device_id = device_ids_[idx];
        (void)std::transform(device_id_columns_ids_map[device_id].begin(), device_id_columns_ids_map[device_id].end(),
                             std::back_inserter(*split_row), [&curr_row](uint32_t x) { return curr_row[x]; });
        // Now if columns changed after map, we don't know which column we should keep,
        // so temporarily we don't support print file_path after ProjectOp.
        split_row->setPath({});
        split_row->setId(curr_row.getId());
        MS_LOG(INFO) << "Sending a split row" << *split_row << " to queue " << device_id;
        RETURN_IF_NOT_OK(server.PushRowToDevice(split_row, device_id));
      }
      send_batch++;
#ifdef ENABLE_DUMP_IR
      for (auto const &md_channel_info : md_channels_info_) {
        md_channel_info->RecordBatchQueue(ChildOpConnectorSize());
        md_channel_info->RecordPreprocessBatch(send_batch);
        md_channel_info->RecordPushEndTime();
      }
#endif
      if (total_batch_ > 0 && send_batch >= total_batch_) {
        is_break_loop = true;
        break;
      }
      RETURN_IF_NOT_OK(child_iterator_->FetchNextTensorRow(&curr_row));
    }

    if (curr_row.eoe() && send_epoch_end_) {
      MS_LOG(INFO) << "MultiDeviceQueueOp: one epoch is already sent, send EOE now.";
      RETURN_IF_NOT_OK(server.PushEOEToDevices());
      stop_send_ = true;
    }

    RETURN_IF_NOT_OK(child_iterator_->FetchNextTensorRow(&curr_row));
  }
  MS_LOG(INFO) << "MultiDeviceQueueOp: send EOF now.";

  RETURN_IF_NOT_OK(server.PushEOFToDevices());
  // now we use this flag to judge whether exception raised.
  if (stop_send_ || !TaskManager::FindMe()->Interrupted()) {
    send_finished_ = true;
  }
  tree_->SetFinished();

  return Status::OK();
}

void MultiDeviceQueueOp::WaitContinueSignal() const {
  constexpr int64_t kSleepTime = 100;
  while (stop_send_ && ascend_keep_waiting_) {
    MS_LOG(INFO) << "stop_send flag is set, waiting for continue signal...";
    std::this_thread::sleep_for(std::chrono::microseconds(kSleepTime));
  }
}

void MultiDeviceQueueOp::Print(std::ostream &out, bool show_all) const {
  if (!show_all) {
    // Call the super class for displaying any common 1-liner info
    PipelineOp::Print(out, show_all);
    // Then show any custom derived-internal 1-liner info for this op
    out << "\n";
  } else {
    // Call the super class for displaying any common detailed info
    PipelineOp::Print(out, show_all);
    // Then show any custom derived-internal stuff
    for (auto channel_name : channel_names_)
      out << "\nChannel name: " << channel_name << "\nPrefetch size: " << prefetch_size_ << "\n";
    out << "\n";
  }
}

void MultiDeviceQueueOp::ProfilingRecorder(bool isProfilingEnable, std::shared_ptr<DeviceQueueTracing> profiling_node,
                                           int64_t send_batch, int32_t tdt_cost, uint64_t *batch_start_time,
                                           uint64_t *end_time, int32_t connector_capacity, int32_t connector_size) {
  // Record the pipeline profiling info
  if (isProfilingEnable) {
    *end_time = ProfilingTime::GetCurMilliSecond();
    // record push tdt time
    profiling_node->Record(TIME, TDT_PUSH_TIME, send_batch + 1, tdt_cost, *end_time);
    int32_t batch_cost = (int32_t)(*end_time - *batch_start_time);
    // record batch time
    profiling_node->Record(TIME, BATCH_TIME, send_batch + 1, batch_cost, *end_time);
    // record pipeline time
    profiling_node->Record(TIME, PIPELINE_TIME, send_batch + 1, batch_cost - tdt_cost, *end_time);
    *batch_start_time = *end_time;
    // record connector depth
    profiling_node->Record(CONNECTOR_DEPTH, connector_capacity, send_batch + 1, connector_size, *end_time);
  }
}
}  // namespace dataset
}  // namespace mindspore
