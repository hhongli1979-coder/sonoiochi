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
#include "util.h"
#include <cstring>
#include <iostream>
#include "include/context.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"

mindspore::tensor::MSTensor *SearchOutputsForSize(mindspore::session::TrainSession *train_session, size_t size) {
  auto outputs = train_session->GetOutputs();
  for (auto it = outputs.begin(); it != outputs.end(); ++it) {
    if (it->second->ElementsNum() == size) return it->second;
  }
  MS_LOG(ERROR) << "Model does not have an output tensor with size:"<<size;
  return nullptr;
}

float GetLoss(mindspore::session::TrainSession *train_session) {
  auto outputsv = SearchOutputsForSize(train_session, 1);  // Search for Loss which is a single value tensor
  if (outputsv == nullptr) {
    return 10000;
  }
  auto loss = reinterpret_cast<float *>(outputsv->MutableData());
  return loss[0];
}
TrainSession *CreateSession(const std::string &ms_file) {
  // create model file
  mindspore::lite::Context context;
  context.device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context.thread_num_ = 1;
  bool train_mode = false;
  size_t size=0;
//  auto *model = mindspore::lite::Model::Import(ms_file.c_str(),size);
  return mindspore::session::TrainSession::CreateSession(ms_file,&context, train_mode);
}

TrainSession *CreateSession(char* model_buffer,size_t buffen_len) {
  // create model file
  mindspore::lite::Context context;
  context.device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context.thread_num_ = 1;
  bool train_mode = false;
  size_t size=0;
//  auto *model = mindspore::lite::Model::Import(ms_file.c_str(),size);
  return mindspore::session::TrainSession::CreateSession(model_buffer,buffen_len,&context, train_mode);
}

// net inference function
std::vector<int> GetInferResult(TrainSession *session,int num_of_class) {
  session->Eval();
  session->RunGraph();
  auto inputs = session->GetInputs();
  auto batch_size = inputs[1]->shape()[0];
  auto outputsv = SearchOutputsForSize(session, batch_size * num_of_class);
//  std::cout<< "ouput tensor name:"<< outputsv->tensor_name()<<std::endl;
  auto scores = reinterpret_cast<float *>(outputsv->MutableData());
  std::vector<int> infer_result(batch_size);
  for (int b = 0; b < batch_size; b++) {
    int max_idx = 0;
    float max_score = scores[num_of_class * b];
    for (int c = 0; c < num_of_class; c++) {
      if (scores[num_of_class * b + c] > max_score) {
        max_score = scores[num_of_class * b + c];
        max_idx = c;
      }
    }
    infer_result[b]=max_idx;
  }
  return infer_result;
}


float CalculateAccuracy(mindspore::session::TrainSession *session,const std::vector<int> &labels,int num_of_class) {
  session->Eval();
  session->RunGraph();
  auto inputs = session->GetInputs();
  auto batch_size = inputs[1]->shape()[0];
  auto outputsv = SearchOutputsForSize(session, batch_size * num_of_class);
//  std::cout<< "ouput tensor name:"<< outputsv->tensor_name()<<std::endl;
  auto scores = reinterpret_cast<float *>(outputsv->MutableData());
  float accuracy = 0.0;
  for (int b = 0; b < batch_size; b++) {
    int max_idx = 0;
    float max_score = scores[num_of_class * b];
    for (int c = 0; c < num_of_class; c++) {
      if (scores[num_of_class * b + c] > max_score) {
        max_score = scores[num_of_class * b + c];
        max_idx = c;
      }
    }
    if (labels[b] == max_idx) accuracy += 1.0;
  }
  return accuracy/batch_size;
}

int UpdateFeatures(TrainSession *train_session,const std::string &update_ms_file, TrainFeatureParam *new_features, int size) {
  train_session->Eval();
  auto status = train_session->UpdateFeatureMaps(update_ms_file, new_features, size);
  if (status != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "update model feature map failed" << update_ms_file;
  }
  return status;
}

int GetFeatures(TrainSession *train_session, mindspore::session::TrainFeatureParam ***feature,
                              int *size) {

  std::vector<mindspore::session::TrainFeatureParam *> new_features;
  auto status = train_session->GetFeatureMaps(&new_features);
  if (status != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "get model feature map failed";
    return mindspore::lite::RET_ERROR;
  }
  *feature = new (std::nothrow) TrainFeatureParam *[new_features.size()];
  if (*feature == nullptr) {
    MS_LOG(ERROR) << "create features failed";
    return mindspore::lite::RET_ERROR;
  }
  for (int i = 0; i < new_features.size(); i++) {
    (*feature)[i] = new_features[i];
  }
  *size = new_features.size();
  return mindspore::lite::RET_OK;
}