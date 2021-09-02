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
#include "tools/optimizer/sparsifier/sparsifier_helper/thread_message.h"
#include "tools/optimizer/sparsifier/calculate_thread.h"
#include "sparsifier_utils.h"

namespace mindspore {
namespace opt {
STATUS CalculateThread::run() {
  calculator_helper_ = new(std::nothrow) CalculatorHelper();
  if (calculator_helper_ == nullptr) {
    MS_LOG(ERROR) << "create CalculatorHelper in CalculateThread.";
    return lite::RET_ERROR;
  }
  std::map<FuncType, std::function<void()>> func_map;
  func_map[kCalculateThreshold] = CalculatorHelper::CalculateThreshold;
  func_map[kCalculateBasic] = CalculatorHelper::CalculateBasic;

  while (true) {
    if (!main_message_queue_.empty()) {
      ThreadMessage message = main_message_queue_.front();
      MS_LOG(INFO) << "get message " << message.ToString();
      switch (message.message_type_) {
        case kShutDown:goto SHUTDOWN;
        case kCallFunc: {
          auto it = func_map.find(message.func_type_);
          if (it != func_map.end()) {
            it->second();
          } else {
            MS_LOG(WARNING) << "unsupported parameter: " << EnumNameFuncType(message.func_type_);
          }
          break;
        }
        case kOneIterationEnd:
          // correct weight variance
          CalculatorHelper::RecorrectWeights();
          break;
        default:break;
      }
      main_message_queue_.pop();
    } else if (!student_message_queue_.empty() && !teacher_message_queue_.empty()) {
      ThreadMessage student_message = student_message_queue_.front();
      MS_LOG(INFO) << "get message " << student_message.ToString();
      ThreadMessage teacher_message = teacher_message_queue_.front();
      MS_LOG(INFO) << "get message " << teacher_message.ToString();
      if (!std::equal(student_message.args.begin(), student_message.args.end(), teacher_message.args.begin())) {
        MS_LOG(ERROR) << "thread update error, need check. student node name: " << student_message.args
                      << " and teacher node name: " << teacher_message.args;
        // should not into this
      }
      // calculate gradient and update
      std::this_thread::sleep_for(std::chrono::milliseconds(kMillisecondsBase));
      student_message_queue_.pop();
      teacher_message_queue_.pop();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(kMillisecondsBase));
    }
  }
  SHUTDOWN:
  MS_LOG(ERROR) << "liuxu end CalculateThread";
  return lite::RET_OK;
}

void CalculateThread::AddCommend(const ThreadMessage& message) {
  if (message.sender_ == kMain) {
    main_message_queue_.push(message);
  } else if (message.sender_ == kTeacher) {
    teacher_message_queue_.push(message);
  } else if (message.sender_ == kStudent) {
    student_message_queue_.push(message);
  } else {
    MS_LOG(ERROR) << "invalid sender of CalculateThread.";
  }
}
}  // namespace opt
}  // namespace mindspore