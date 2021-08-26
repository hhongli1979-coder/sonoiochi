/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef LITE_POST_TRAINING_SPARSIFIER_H
#define LITE_POST_TRAINING_SPARSIFIER_H

#include <string>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cfloat>
#include <map>
#include "sparsifier.h"
#include "src/lite_session.h"
#include "tools/converter/sparsifier/sparsify_utils.h"

namespace mindspore::lite::sparsify {
class Calibrator;

class PostTrainingSparsifier : public Sparsifier {
 public:
  PostTrainingSparsifier(FuncGraphPtr graph, std::string path);

  ~PostTrainingSparsifier() override;

  int DoSparsify(FuncGraphPtr func_graph) override;

 private:
  int epochs;
  float lr;
  int bs;
  FuncGraphPtr teacher_graph;
  std::unique_ptr<Calibrator> calibrator_;

  session::LiteSession *teacher_session_{nullptr};
  Model *teacher_model_{nullptr};
  session::LiteSession *student_session_{nullptr};
  Model *student_model_{nullptr};

  int PreProcess();

  int DoInferenceAndTraining();

};

class Calibrator {
public:
  explicit Calibrator(std::string path);

  ~Calibrator() = default;

  STATUS ReadConfig();

  STATUS CollectImages();

  STATUS GenerateInputData(size_t input_index, size_t image_index, mindspore::tensor::MSTensor *tensor) const;

  STATUS AddStudentSparsifiedOp(const CNodePtr &node);

  STATUS AddTeacherSparsifiedOp(const CNodePtr &node);

  size_t GetBatchNum() const { return config_param_.batch_count; }

  uint32_t GetThreadNum() const { return config_param_.thread_num; }

  size_t GetInputNum() const { return config_param_.image_paths.size(); }

  std::unordered_map<std::string, std::vector<float>> GetStudentNodes() { return student_nodes; }

  std::unordered_map<std::string, std::vector<float>> GetTeacherNodes() { return teacher_nodes; }


  PostSparsifyConfig config_param_;

private:
  std::vector<std::vector<std::string>> images_;  // multi_input, echo input has multi input data

  std::string config_path_;
  std::unordered_map<std::string, std::vector<float>> student_nodes;
  std::unordered_map<std::string, std::vector<float>> teacher_nodes;
//  std::vector<CNodePtr> student_nodes;
//  std::vector<CNodePtr> teacher_nodes;
};
}
#endif //LITE_POST_TRAINING_SPARSIFIER_H
