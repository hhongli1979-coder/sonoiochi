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

#include "minddata/dataset/engine/tree_modifier.h"
#include <string>
#include "minddata/dataset/engine/datasetops/batch_op.h"
#include "minddata/dataset/engine/datasetops/map_op/map_op.h"

namespace mindspore {
namespace dataset {
using steady_clock = std::chrono::steady_clock;
Status AutotuneCallback::DSNStepBegin(const CallbackParam &cb_param) {
  // check if the queue is empty, no need to wait until a change request is ready
  if (!change_request_queue_->empty()) {
    ChangeRequestPtr change_request;
    RETURN_IF_NOT_OK(change_request_queue_->PopFront(&change_request));
    RETURN_IF_NOT_OK(change_request->ApplyChange(op_));
  }
  return Status::OK();
}

Status AutotuneCallback::DSBegin(const CallbackParam &cb_param) { return Status::OK(); }

Status AutotuneCallback::DSEpochBegin(const CallbackParam &cb_param) { return Status::OK(); }

Status AutotuneCallback::DSEnd(const CallbackParam &cb_param) { return Status::OK(); }

Status AutotuneCallback::DSEpochEnd(const CallbackParam &cb_param) { return Status::OK(); }

Status AutotuneCallback::DSNStepEnd(const CallbackParam &cb_param) { return Status::OK(); }

bool AutotuneCallback::IsBeginNeeded() { return false; }

bool AutotuneCallback::IsEpochBeginNeeded() { return false; }

bool AutotuneCallback::IsNStepBeginNeeded() { return true; }

bool AutotuneCallback::IsEndNeeded() { return false; }

bool AutotuneCallback::IsEpochEndNeeded() { return false; }

bool AutotuneCallback::IsNStepEndNeeded() { return false; }

Status AutotuneCallback::PushChangeRequest(ChangeRequestPtr change_request) {
  RETURN_IF_NOT_OK(change_request_queue_->Add(change_request));
  return Status::OK();
}

Status ChangeNumWorkersRequest::ApplyChange(DatasetOp *op) {
  int32_t diff = num_workers_ - op->NumWorkers();
  if (diff > 0) {
    RETURN_IF_NOT_OK(op->AddNewWorkers(diff));
  } else if (diff < 0) {
    RETURN_IF_NOT_OK(op->RemoveWorkers(-1 * diff));
  }
  return Status::OK();
}

TreeModifier::TreeModifier(const TreeAdapter *adapter) : TreeModifier(adapter->tree_.get()) {}

#ifdef ENABLE_PYTHON
Status TreeModifier::IsPythonMpEfficient(const int32_t &op_id, bool *result) const {
  auto iter = python_mp_callbacks_.find(op_id);
  CHECK_FAIL_RETURN_UNEXPECTED(iter != python_mp_callbacks_.end(), "There is no python_mp_callbacks for this op!");
  std::shared_ptr<PythonMpCallback> callback = iter->second;

  double enabled_count = static_cast<double>(callback->enabled_times_[callback->enabled_times_.size() - 1].second -
                                             callback->enabled_times_[0].second);
  double disabled_count = static_cast<double>(callback->disabled_times_[callback->disabled_times_.size() - 1].second -
                                              callback->disabled_times_[0].second);

  CHECK_FAIL_RETURN_UNEXPECTED(
    callback->enabled_times_.size() > 1,
    "[Internal] Not enough samples for Python MP enabled found for op: " + callback->op_->Name());
  CHECK_FAIL_RETURN_UNEXPECTED(
    callback->disabled_times_.size() > 1,
    "[Internal] Not enough samples for Python MP disabled found for op: " + callback->op_->Name());

  auto enabled_duration =
    std::chrono::duration_cast<std::chrono::nanoseconds>(
      callback->enabled_times_[callback->enabled_times_.size() - 1].first - callback->enabled_times_[0].first)
      .count();
  auto disabled_duration =
    std::chrono::duration_cast<std::chrono::nanoseconds>(
      callback->disabled_times_[callback->disabled_times_.size() - 1].first - callback->disabled_times_[0].first)
      .count();
  if (enabled_duration / enabled_count < disabled_duration / disabled_count) {
    *result = true;
  } else {
    *result = false;
  }
  return Status::OK();
}

Status TreeModifier::IsPythonMpSampleReady(const int32_t &op_id, const bool is_mp_enabled, bool *result) const {
  auto iter = python_mp_callbacks_.find(op_id);
  CHECK_FAIL_RETURN_UNEXPECTED(iter != python_mp_callbacks_.end(), "There is no python_mp_callbacks for this op!");
  auto callback = iter->second;
  constexpr uint64_t minimum_size = 2;
  if (is_mp_enabled) {
    if (callback->enabled_times_.size() < minimum_size) {
      return Status::OK();
    }
    *result = (callback->enabled_times_[callback->enabled_times_.size() - 1].second -
               callback->enabled_times_[0].second) >= kMinPythonMpSamples;
  } else {
    if (callback->disabled_times_.size() < minimum_size) {
      return Status::OK();
    }
    *result = (callback->disabled_times_[callback->disabled_times_.size() - 1].second -
               callback->disabled_times_[0].second) >= kMinPythonMpSamples;
  }
  return Status::OK();
}

Status TreeModifier::UpdatePythonMpSampleCollection(const int32_t &op_id, const bool &enable_sample_collection) {
  auto iter = python_mp_callbacks_.find(op_id);
  CHECK_FAIL_RETURN_UNEXPECTED(iter != python_mp_callbacks_.end(), "This Op doesn't have a Python MP callback!");
  if (enable_sample_collection) {
    iter->second->StartDataCollection();
  } else {
    iter->second->StopDataCollection();
  }
  return Status::OK();
}

Status ChangePythonMpRequest::ApplyChange(DatasetOp *op) {
  auto python_op1 = dynamic_cast<PythonRuntime<std::unique_ptr<MapWorkerJob>, TensorRow> *>(op);
  if (python_op1 != nullptr) {
    if (enable_python_mp_) {
      RETURN_IF_NOT_OK(python_op1->EnablePythonMp());
    } else {
      RETURN_IF_NOT_OK(python_op1->DisablePythonMp());
    }
    return Status::OK();
  }
  auto python_op2 = dynamic_cast<PythonRuntime<std::pair<std::unique_ptr<TensorQTable>, CBatchInfo>, TensorRow> *>(op);
  CHECK_FAIL_RETURN_UNEXPECTED(python_op2 != nullptr,
                               "PythonMp is only supported for Map and Batch ops, got:" + op->Name());
  if (enable_python_mp_) {
    RETURN_IF_NOT_OK(python_op2->EnablePythonMp());
  } else {
    RETURN_IF_NOT_OK(python_op2->DisablePythonMp());
  }
  return Status::OK();
}
#endif
}  // namespace dataset
}  // namespace mindspore
