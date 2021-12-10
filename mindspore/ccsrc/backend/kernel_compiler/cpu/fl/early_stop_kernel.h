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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FL_EARLY_STOP_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FL_EARLY_STOP_H_

#include <vector>
#include <string>
#include <memory>
#include <functional>
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "backend/kernel_compiler/cpu/cpu_kernel_factory.h"
#include "fl/worker/fl_worker.h"

namespace mindspore {
namespace kernel {
// The duration between two early stop requests.
constexpr int kRetryDurationOfEarlyStop = 500;
// Retry for 3000 minutes.
constexpr int kMaxRetryTime = 360000;
class EarlyStopKernel : public CPUKernel {
 public:
  EarlyStopKernel() = default;
  ~EarlyStopKernel() override = default;

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &, const std::vector<AddressPtr> &) {
    MS_LOG(INFO) << "Launching client EarlyStopKernel";
    uint32_t retry_time = 0;
    do {
      retry_time++;
      if (!fl::worker::FLWorker::GetInstance().SendToScheduler(mindspore::fl::kEarlyStop)) {
        MS_LOG(WARNING) << "Sending request for EarlyStop to scheduler failed.";
        std::this_thread::sleep_for(std::chrono::milliseconds(kRetryDurationOfEarlyStop));
      } else {
        break;
      }
    } while (retry_time < kMaxRetryTime);

    MS_LOG(INFO) << "send early stop success.";
    fl::worker::FLWorker::GetInstance().SetIterationCompleted();
    return true;
  }

  void Init(const CNodePtr &kernel_node) {
    MS_EXCEPTION_IF_NULL(kernel_node);
    input_size_list_.push_back(sizeof(float));
    input_size_list_.push_back(sizeof(float));
    output_size_list_.push_back(sizeof(float));
  }

  void InitKernel(const CNodePtr &kernel_node) { return; }

 protected:
  void InitSizeLists() { return; }
};
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_FL_EARLY_STOP_H_
