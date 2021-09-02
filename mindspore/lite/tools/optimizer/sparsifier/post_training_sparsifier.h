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

#ifndef MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_POST_TRAINING_SPARSIFIER_H_
#define MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_POST_TRAINING_SPARSIFIER_H_

#include "tools/optimizer/sparsifier/sparsifier_helper/memory_helper.h"
#include "tools/optimizer/sparsifier/teacher_infer_thread.h"
#include "tools/optimizer/sparsifier/calculate_thread.h"
#include "backend/optimizer/common/pass.h"
#include "tools/converter/export_model.h"

namespace mindspore {
namespace opt {
class PostTrainingSparsifier : public Pass {
 public:
  explicit PostTrainingSparsifier(const converter::Flags *flags)
    : Pass("post_training_sparsifier"),
      flags_(flags) {};
  ~PostTrainingSparsifier() override = default;
  bool Run(const FuncGraphPtr &func_graph) override;

 private:
  bool PreProcess(const FuncGraphPtr &func_graph);
  STATUS FindSparsifyNodes(const FuncGraphPtr &func_graph, int id);
  bool CanOpPostSparsified(const CNodePtr &cnode);
  static void RunCalculateThread();
  static void RunTeacherInferThread();
  STATUS GetInputData();
  STATUS MallocInputData(const FuncGraphPtr &func_graph);
  STATUS InferShapeAtBatchSize(const FuncGraphPtr &func_graph, float batch_size);

  const converter::Flags *flags_;
  PostSparsifyConfig post_sparsify_config_{};
  static MemoryHelper &memory_helper_;
  static TeacherInferThread &teacher_infer_;
  static CalculateThread &calculator_;
  std::thread *teacher_infer_thread_ = nullptr;
  std::thread *calculater_thread_ = nullptr;
  InferHelper *student_infer_ = nullptr;
  float origin_batch_size_ = 0.0f;
};
}  // namespace opt
}  // namespace mindspore

#endif //MINDSPORE_MINDSPORE_LITE_TOOLS_OPTIMIZER_SPARSIFIER_POST_TRAINING_SPARSIFIER_H_
