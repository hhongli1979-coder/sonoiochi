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
#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_INFER_HELPER_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_INFER_HELPER_H_

#include <base/base.h>
#include <tools/optimizer/sparsifier/calculate_thread.h>
#include "thread_message.h"
#include "tools/optimizer/sparsifier/sparsifier_helper/memory_helper.h"
#include "tools/converter/converter_flags.h"

using mindspore::lite::STATUS;
using mindspore::lite::RET_OK;
using mindspore::lite::RET_ERROR;
namespace mindspore {
namespace opt {
class InferHelper {
 public:
  InferHelper(const FuncGraphPtr &func_graph, const converter::Flags *flags, PostSparsifyConfig &post_sparsify_config, const MessageSender sender) :
    func_graph_(func_graph), flags_(flags), post_sparsify_config_(post_sparsify_config), sender_(sender) {};
  ~InferHelper() = default;
  STATUS Infer();
 private:
  const FuncGraphPtr &func_graph_ = nullptr;
  const converter::Flags *flags_;
  PostSparsifyConfig &post_sparsify_config_;
  const MessageSender sender_;
  MemoryHelper &memory_helper_ = MemoryHelper::get_instance();
  CalculateThread &calculate_thread_ = CalculateThread::get_instance();
};
}  // namespace opt
}  // namespace mindspore


#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_CONVERTER_SPARSIFIER_SPARSIFIER_HELPER_INFER_HELPER_H_
