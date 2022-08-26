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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_PERF_PYTHON_MP_CB_H
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_PERF_PYTHON_MP_CB_H

#include <chrono>
#include <memory>
#include <utility>
#include <vector>
#include "minddata/dataset/callback/callback_param.h"
#include "minddata/dataset/callback/ds_callback.h"
#include "minddata/dataset/engine/datasetops/dataset_op.h"

namespace mindspore {
namespace dataset {
class TreeModofier;
using steady_clock = std::chrono::steady_clock;
/// A callback class used by AutoTune to collect timing data
class PythonMpCallback : public DSCallback {
  friend class TreeModifier;

 public:
  PythonMpCallback(int32_t step_size, DatasetOp *op) : DSCallback(step_size), op_(op), collect_data_(false) {}
  ~PythonMpCallback() = default;

  Status DSNStepBegin(const CallbackParam &cb_param) override;
  Status DSBegin(const CallbackParam &cb_param) override;
  Status DSEpochBegin(const CallbackParam &cb_param) override;
  Status DSEnd(const CallbackParam &cb_param) override;
  Status DSEpochEnd(const CallbackParam &cb_param) override;
  Status DSNStepEnd(const CallbackParam &cb_param) override;

  bool IsBeginNeeded() override;
  bool IsEpochBeginNeeded() override;
  bool IsNStepBeginNeeded() override;
  bool IsEndNeeded() override;
  bool IsEpochEndNeeded() override;
  bool IsNStepEndNeeded() override;

  void StartDataCollection();
  void StopDataCollection();

 private:
  DatasetOp *op_;
  std::vector<std::pair<steady_clock::time_point, uint64_t>> enabled_times_;
  std::vector<std::pair<steady_clock::time_point, uint64_t>> disabled_times_;
  bool collect_data_;
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_PERF_PYTHON_MP_CB_H
