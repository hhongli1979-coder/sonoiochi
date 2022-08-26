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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_PYTHON_RUNTIME_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_PYTHON_RUNTIME_H_

#include <memory>
#include <utility>
#include <vector>

#include "minddata/dataset/api/python/python_mp.h"
#include "minddata/dataset/engine/datasetops/dataset_op.h"
#include "minddata/dataset/engine/datasetops/parallel_op.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
template <typename T, typename S>
class PythonRuntime : public ParallelOp<T, S> {
  friend class ChangePythonMpRequest;

 public:
  PythonRuntime<T, S>(int32_t num_workers, int32_t op_connector_size)
      : ParallelOp<T, S>(num_workers, op_connector_size), python_mp_(nullptr) {}

  ~PythonRuntime() = default;

  /// \brief Set the instance of Python multiprocessing which is passed from Python
  /// \param python_mp PythonMultiprocessingRuntime object
  void SetPythonMp(std::shared_ptr<PythonMultiprocessingRuntime> python_mp) { this->python_mp_ = std::move(python_mp); }

  /// \brief Whether Python MP is enabled or not.
  /// \return bool
  bool IsPythonMpEnabled() const {
#ifdef ENABLE_PYTHON
    return this->python_mp_ != nullptr && this->python_mp_->is_mp_enabled();
#else
    return false;
#endif
  }

  /// \brief First create the Python MP pool and shared memory (if requested by user) and then launch the op.
  /// \return Status error code
  Status Launch() override {
#ifdef ENABLE_PYTHON
    // Only launch Python MP if user has set it to true initially.
    if (this->python_mp_ != nullptr && this->python_mp_->is_mp_enabled() == true) {
      MS_LOG(INFO) << "Launching Python Multiprocessing for Op:" << this->id();
      python_mp_->launch(this->num_workers_, this->id());
    }
#endif
    return DatasetOp::Launch();
  }

  /// \brief Return the list of PIDs of worker processes
  /// \return vector of int
  std::vector<int32_t> GetMPWorkerPIDs() const {
#ifdef ENABLE_PYTHON
    if (IsPythonMpEnabled()) {
      return python_mp_->get_pids();
    }
#endif
    return DatasetOp::GetMPWorkerPIDs();
  }

  /// Add new workers to the op. The function will have to wait for all workers to process current rows.
  /// Then it adds new threads to the list. Finally, it will update Python multiprocessing pool accordingly.
  /// \note The caller of this function has to be the main thread of the op, since it's the only entity responsible to
  /// push rows to workers_in_queue
  /// \return Status The status code returned
  Status AddNewWorkers(int32_t num_new_workers) override {
    RETURN_IF_NOT_OK((ParallelOp<T, S>::AddNewWorkers(num_new_workers)));
#ifdef ENABLE_PYTHON
    if (IsPythonMpEnabled()) {
      CHECK_FAIL_RETURN_UNEXPECTED(num_new_workers > 0, "Number of workers added should be greater than 0.");
      python_mp_->add_new_workers(num_new_workers);
    }
#endif
    return Status::OK();
  }

  /// Remove workers from the op. The function will have to wait for all workers to process current rows.
  /// Then it removes threads from the list. Finally, it will update Python multiprocessing pool accordingly.
  /// \note The caller of this function has to be the main thread of the Op, since it's the only entity responsible to
  /// remove rows from workers_in_queue
  /// \return Status The status code returned
  Status RemoveWorkers(int32_t num_workers) override {
    RETURN_IF_NOT_OK((ParallelOp<T, S>::RemoveWorkers(num_workers)));
#ifdef ENABLE_PYTHON
    if (IsPythonMpEnabled()) {
      CHECK_FAIL_RETURN_UNEXPECTED(num_workers > 0, "Number of workers removed should be greater than 0.");
      python_mp_->remove_workers(num_workers);
    }
#endif
    return Status::OK();
  }

#ifdef ENABLE_PYTHON

 private:
  /// \brief Enable Python multiprocessing (when requested by autotune)
  /// \return Status error code
  Status EnablePythonMp() {
    // Only enable Python MP if it was disabled
    if (this->python_mp_ != nullptr && this->python_mp_->is_mp_enabled() == false) {
      MS_LOG(INFO) << "Attempting to relaunch python MP ... wait started";
      // wait for workers to process the current rows
      RETURN_IF_NOT_OK(this->WaitForWorkers());
      MS_LOG(INFO) << "Attempting to relaunch python MP ... wait completed";
      this->python_mp_->launch(this->num_workers_, this->id());
      MS_LOG(INFO) << "Attempting to relaunch python MP ... launch completed";
    }
    return Status::OK();
  }

  /// \brief Disable Python multiprocessing (when requested by autotune)
  /// \return Status error code
  Status DisablePythonMp() {
    if (IsPythonMpEnabled()) {
      MS_LOG(INFO) << "Attempting to terminate python MP ... wait started";
      // wait for workers to process the current rows
      RETURN_IF_NOT_OK(this->WaitForWorkers());
      MS_LOG(INFO) << "Attempting to terminate python MP ... wait completed";
      this->python_mp_->terminate();
      MS_LOG(INFO) << "Attempting to terminate python MP ... terminate completed";
    }
    return Status::OK();
  }
#endif

  std::shared_ptr<PythonMultiprocessingRuntime> python_mp_;  // Python multiprocessing instance
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_DATASETOPS_PYTHON_RUNTIME_H_
