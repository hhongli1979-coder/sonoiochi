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

#include "minddata/dataset/engine/perf/python_mp_cb.h"
#include <utility>
#include "minddata/dataset/callback/callback_param.h"
#include "minddata/dataset/engine/datasetops/batch_op.h"
#include "minddata/dataset/engine/datasetops/map_op/map_op.h"

namespace mindspore {
namespace dataset {
Status PythonMpCallback::DSNStepBegin(const CallbackParam &cb_param) { return Status::OK(); }

Status PythonMpCallback::DSBegin(const CallbackParam &cb_param) { return Status::OK(); }

Status PythonMpCallback::DSEpochBegin(const CallbackParam &cb_param) { return Status::OK(); }

Status PythonMpCallback::DSEnd(const CallbackParam &cb_param) { return Status::OK(); }

Status PythonMpCallback::DSEpochEnd(const CallbackParam &cb_param) { return Status::OK(); }

Status PythonMpCallback::DSNStepEnd(const CallbackParam &cb_param) {
  if (collect_data_) {
    auto python_op1 = dynamic_cast<PythonRuntime<std::unique_ptr<MapWorkerJob>, TensorRow> *>(op_);
    if (python_op1 != nullptr) {
      if (python_op1->IsPythonMpEnabled()) {
        enabled_times_.emplace_back(steady_clock::now(), cb_param.cur_step_num_);
      } else {
        disabled_times_.emplace_back(steady_clock::now(), cb_param.cur_step_num_);
      }
      return Status::OK();
    }
    auto python_op2 =
      dynamic_cast<PythonRuntime<std::pair<std::unique_ptr<TensorQTable>, CBatchInfo>, TensorRow> *>(op_);
    CHECK_FAIL_RETURN_UNEXPECTED(python_op2 != nullptr,
                                 "PythonMp is only supported for Map and Batch ops, got:" + op_->Name());
    if (python_op2->IsPythonMpEnabled()) {
      enabled_times_.emplace_back(steady_clock::now(), cb_param.cur_step_num_);
    } else {
      disabled_times_.emplace_back(steady_clock::now(), cb_param.cur_step_num_);
    }
  }
  return Status::OK();
}

void PythonMpCallback::StartDataCollection() { collect_data_ = true; }

void PythonMpCallback::StopDataCollection() {
  auto ms = std::chrono::milliseconds(1);
  collect_data_ = false;
  MS_LOG(INFO) << "stopping collecting data! collected steps: "
               << (enabled_times_[enabled_times_.size() - 1].second - enabled_times_[0].second) << " "
               << (disabled_times_[disabled_times_.size() - 1].second - disabled_times_[0].second);

  if (enabled_times_.size() == 0) {
    return;
  }
  if (disabled_times_.size() == 0) {
    return;
  }

  MS_LOG(INFO) << "Collected data: "
               << " EnDuration: " << ((enabled_times_[enabled_times_.size() - 1].first - enabled_times_[0].first) / ms)
               << " DisDuration: "
               << ((disabled_times_[disabled_times_.size() - 1].first - disabled_times_[0].first) / ms);
}

bool PythonMpCallback::IsBeginNeeded() { return false; }

bool PythonMpCallback::IsEpochBeginNeeded() { return false; }

bool PythonMpCallback::IsNStepBeginNeeded() { return false; }

bool PythonMpCallback::IsEndNeeded() { return false; }

bool PythonMpCallback::IsEpochEndNeeded() { return false; }

bool PythonMpCallback::IsNStepEndNeeded() { return true; }
}  // namespace dataset
}  // namespace mindspore
