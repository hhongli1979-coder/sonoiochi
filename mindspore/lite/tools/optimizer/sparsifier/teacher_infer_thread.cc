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
#include "teacher_infer_thread.h"
#include "sparsifier_utils.h"
namespace mindspore {
namespace opt {
STATUS TeacherInferThread::run() {
  infer_helper_ = new(std::nothrow)InferHelper(func_graph_, flags_, post_sparsify_config_, kTeacher);
  if (infer_helper_ == nullptr) {
    MS_LOG(ERROR) << "create infer helper failed.";
    return lite::RET_ERROR;
  }
  while (true) {
    if (!message_queue_.empty()) {
      ThreadMessage message = message_queue_.front();
      MS_LOG(ERROR) << "get message " << message.ToString();
      switch (message.message_type_) {
        case kCallFunc: {
          switch (message.func_type_) {
            case kInfer: {
              auto ret = Infer();
              if (ret != lite::RET_OK) {
                MS_LOG(ERROR) << "infer failed.";
              }
              ThreadMessage message_one_iter{kTeacher, kOneIterationEnd, kNoneFunc};
              calculator_.AddCommand(message_one_iter);
              break;
            }
            default:break;
          }
          break;
        }
        case kOneIterationEnd:break;
        case kShutDown:goto SHUTDOWN;
        default:break;
      }
      message_queue_.pop();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(kMillisecondsBase));
    }
  }
  SHUTDOWN:
  MS_LOG(ERROR) << "liuxu end InferThread";
  return lite::RET_OK;
}
void TeacherInferThread::AddCommand(const ThreadMessage message) {
  message_queue_.push(message);
}
STATUS TeacherInferThread::Infer() {
  infer_helper_ = new(std::nothrow)InferHelper(func_graph_, flags_, post_sparsify_config_, kTeacher);
  if (infer_helper_ == nullptr) {
    MS_LOG(ERROR) << "create infer helper failed.";
    return lite::RET_ERROR;
  }
  STATUS ret = infer_helper_->Infer();
  if (ret !=lite::RET_OK) {
    MS_LOG(ERROR) << "infer failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}
}  // namespace opt
}  // namespace mindspore