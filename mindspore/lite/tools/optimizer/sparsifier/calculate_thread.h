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
#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_CALCULATE_THREAD_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_CALCULATE_THREAD_H_
#include <include/errorcode.h>
#include <tools/optimizer/sparsifier/sparsifier_helper/thread_message.h>
#include "tools/optimizer/sparsifier/sparsifier_helper/memory_helper.h"
#include "tools/optimizer/sparsifier/sparsifier_helper/calculator_helper.h"
#include "tools/optimizer/sparsifier/sparsifier_helper/message_queue.h"
using mindspore::lite::STATUS;
namespace mindspore::opt {
 class CalculateThread {
  public:
   CalculateThread(const CalculateThread &) = delete;
   CalculateThread &operator=(const CalculateThread &) {
     return get_instance();
   };
   ~CalculateThread() = default;
   static CalculateThread &get_instance() {
     static CalculateThread instance;
     return instance;
   }
   STATUS run();
   void AddCommend(const ThreadMessage& message);
  private:
   CalculateThread() = default;
   CalculatorHelper *calculator_helper_ = nullptr;
   MessageQueue<ThreadMessage> teacher_message_queue_;
   MessageQueue<ThreadMessage> student_message_queue_;
   MessageQueue<ThreadMessage> main_message_queue_;

 };
}  // namespace mindspore

#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_CALCULATE_THREAD_H_
