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

#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_INFER_THREAD_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_INFER_THREAD_H_

#include <base/base.h>
#include <include/errorcode.h>
#include <tools/optimizer/sparsifier/sparsifier_helper/infer_helper.h>
#include "tools/optimizer/sparsifier/sparsifier_helper/message_queue.h"
#include "tools/optimizer/sparsifier/sparsifier_helper/thread_message.h"
#include "tools/optimizer/sparsifier/sparsifier_helper/calculator_helper.h"
#include "tools/optimizer/sparsifier/calculate_thread.h"
using mindspore::lite::STATUS;
namespace mindspore {
namespace opt {
class TeacherInferThread {
 public:
  ~TeacherInferThread() = default;
  TeacherInferThread(const TeacherInferThread &) = delete;
  TeacherInferThread &operator=(const TeacherInferThread &) {
    return get_instance();
  };
  static TeacherInferThread &get_instance() {
    static TeacherInferThread instance;
    return instance;
  }

  void SetFunGraph(FuncGraphPtr func_graph) {
    func_graph_ = func_graph;
  }

  void SetFlags(const converter::Flags *flags) {
    flags_ = flags;
  }

  void SetPostSparsifyConfig(PostSparsifyConfig &post_sparsify_config) {
    post_sparsify_config_ = post_sparsify_config;
  }

  STATUS run();
  STATUS Infer();
  void AddCommand(ThreadMessage message);

 private:
  TeacherInferThread() = default;

  FuncGraphPtr func_graph_ = nullptr;
  MessageQueue<ThreadMessage> message_queue_;
  InferHelper *infer_helper_ = nullptr;
  CalculateThread &calculator_ = CalculateThread::get_instance();
  const converter::Flags *flags_ = nullptr;
  PostSparsifyConfig post_sparsify_config_;
};
}  // namespace opt
}  // namespace mindspore

#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_INFER_THREAD_H_
