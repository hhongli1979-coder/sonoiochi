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

#include <fstream>
#include <numeric>
#include <thread>
#include <future>
#include "tools/converter/sparsifier/post_training_sparsifier.h"
#include "ir/func_graph_cloner.h"
#include "tools/converter/export_model.h"


using std::string;
using std::vector;

namespace mindspore::lite::sparsify {
//PostTrainingSparsifier::PostTrainingSparsifier(FuncGraphPtr graph, std::string path) : Sparsifier(std::move(graph)) {
//  MS_ASSERT(graph != nullptr);
//  auto graph_cloner = Cloner();
//  graph_cloner.AddClone(funcGraph, teacher_graph);
//  graph_cloner.Run();
////  teacher_graph = std::make_unique<>()
//}

STATUS Calibrator::ReadConfig() { return ParseConfigFile(config_path_, &config_param_); }

Calibrator::Calibrator(string path)
    : config_path_(std::move(path)) {}

PostTrainingSparsifier::PostTrainingSparsifier(FuncGraphPtr graph, string path): Sparsifier(std::move(graph)) {
  MS_ASSERT(graph != nullptr);

  calibrator_ = std::make_unique<Calibrator>(std::move(path));
  if (calibrator_ == nullptr) {
    MS_LOG(ERROR) << "create calibrator failed!";
    return;
  }
}

PostTrainingSparsifier::~PostTrainingSparsifier() {
  delete teacher_session_;
  delete teacher_model_;
  delete student_session_;
  delete student_model_;
}

STATUS PostTrainingSparsifier::PreProcess() {
  // 2. collect image files
  auto status = calibrator_->CollectImages();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "collect images failed!";
    return status;
  }
  // 3. collect to be quantized operators
  // from user input
  SparsifyStrategy strategy(kMillisecondsBase);
  auto cnodes = funcGraph->GetOrderedCnodes();
  for (auto &cnode : cnodes) {
    AnfNodePtr anf = std::dynamic_pointer_cast<AnfNode>(cnode);
    if (anf == nullptr) {
      MS_LOG(ERROR) << " cnode is null";
      return RET_NULL_PTR;
    }
    if (strategy.CanOpPostSparsified(anf)) {
      calibrator_->AddStudentSparsifiedOp(cnode);
    }
  }

  auto tnodes = teacher_graph->GetOrderedCnodes();
  for (auto &tnode : tnodes) {
    AnfNodePtr anf = std::dynamic_pointer_cast<AnfNode>(tnode);
    if (anf == nullptr) {
      MS_LOG(ERROR) << " tnode is null";
      return RET_NULL_PTR;
    }
    if (strategy.CanOpPostSparsified(anf)) {
      calibrator_->AddTeacherSparsifiedOp(tnode);
    }
  }

  return RET_OK;
}

STATUS Calibrator::AddStudentSparsifiedOp(const CNodePtr &node) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "To be sparsified node is null";
    return RET_ERROR;
  }
  string name = node->fullname_with_scope();
  std::vector<float> temp;
  student_nodes[name] = std::move(temp);
  return RET_OK;
}

STATUS Calibrator::AddTeacherSparsifiedOp(const CNodePtr &node) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "To be sparsified node is null";
    return RET_ERROR;
  }
  string name = node->fullname_with_scope();
  std::vector<float> temp;
  teacher_nodes[name] = std::move(temp);
  return RET_OK;
}

STATUS Calibrator::CollectImages() {
  return CollectCalibInputs(config_param_.image_paths, config_param_.batch_count, &images_);
}

STATUS PostTrainingSparsifier::DoSparsify(FuncGraphPtr func_graph) {
  MS_LOG(INFO) << "start to parse config file";
  if (this->calibrator_ == nullptr) {
    MS_LOG(ERROR) << "calibrator is null!";
    return RET_ERROR;
  }
  // 1. generate config param
  STATUS status = calibrator_->ReadConfig();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "read proto text failed!";
    return status;
  }

  teacher_graph = CloneFuncGraph(func_graph);
  if (this->teacher_graph == nullptr) {
    MS_LOG(ERROR) << "failed to make a deepcopy of func graph!";
    return RET_ERROR;
  }


  status = PreProcess();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "do pre process failed!";
    return status;
  }

  MS_LOG(INFO) << "start create session";
  auto sm = CreateSessionByFuncGraph(func_graph, flags, calibrator_->GetThreadNum());
  student_session_ = sm.session;
  student_model_ = sm.model;

  if (student_session_ == nullptr || student_model_ == nullptr) {
    MS_LOG(ERROR) << "create session failed!";
    return RET_ERROR;
  }

  status = DoInferenceAndTraining();

  return RET_OK;
}

/**
 * 1. create input tensor
 * 2. insert callback to session
 * 3. run session
 **/
STATUS PostTrainingSparsifier::DoInferenceAndTraining() {
  // get input tensor
  vector<mindspore::tensor::MSTensor *> inputs = student_session_->GetInputs();
  if (inputs.size() != calibrator_->GetInputNum()) {
    MS_LOG(ERROR) << "model's input tensor cnt: " << inputs.size() << " != " << calibrator_->GetInputNum();
    return RET_ERROR;
  }

  for (size_t i = 0; i < calibrator_->GetBatchNum(); i++) {
    // set multi-input data
    for (size_t input_index = 0; input_index < inputs.size(); input_index++) {
      STATUS status = calibrator_->GenerateInputData(input_index, i, inputs[input_index]);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "generate input data from images failed!";
        return RET_ERROR;
      }
    }

    KernelCallBack afterCallBack = [&](const std::vector<mindspore::tensor::MSTensor *> &afterInputs,
                                       const std::vector<mindspore::tensor::MSTensor *> &afterOutputs,
                                       const CallBackParam &callParam) -> bool {
      auto studentNodes = calibrator_->GetStudentNodes();
      if (studentNodes.find(callParam.node_name) == studentNodes.end()) {
        return true;
      }
      for (const auto &tensor : afterOutputs) {
        const auto *tensor_data = static_cast<const float *>(tensor->data());
        size_t elem_count = tensor->ElementsNum();
        vector<float> data(tensor_data, tensor_data + elem_count);
        studentNodes[callParam.node_name] = data;
      }
      return true;
    };
    auto status = student_session_->RunGraph(nullptr, afterCallBack);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "run model failed!";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}