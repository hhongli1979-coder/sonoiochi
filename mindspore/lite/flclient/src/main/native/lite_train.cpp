/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "lite_train.h"
#include <climits>
#include <cstring>
#include <fstream>
#include <iostream>
#include "include/context.h"
#include "include/errorcode.h"
#include "src/common/log_adapter.h"

static char *fl_lenet_I0 = 0;
static char *fl_lenet_I1 = 0;
unsigned int seed_ = time(NULL);

std::vector<int> FillInputData(mindspore::session::TrainSession *train_session, int batch_num, int batch_idx,
                               bool serially) {
  std::vector<int> labels_vec;
  auto inputs = train_session->GetInputs();
  int batch_size = inputs[0]->shape()[0];
  int data_size = inputs[0]->ElementsNum() / batch_size;
  int num_classes = inputs[1]->shape()[1];
  float *input_data = reinterpret_cast<float *>(inputs.at(0)->MutableData());
  auto labels = reinterpret_cast<float *>(inputs.at(1)->MutableData());
  std::fill(labels, labels + inputs.at(1)->ElementsNum(), 0.f);
  int label_idx = 0;
  int idx = 0;
  for (int i = 0; i < batch_size; i++) {
    if (serially) {
      idx = i;
      std::memcpy(input_data + i * data_size,
                  (float *)fl_lenet_I0 + +batch_idx * inputs[0]->ElementsNum() + idx * data_size,
                  data_size * sizeof(float));
      label_idx = *(reinterpret_cast<int *>(fl_lenet_I1) + batch_idx * batch_size + idx);
    } else {
      idx = rand_r(&seed_) % (batch_num * batch_size);
      std::memcpy(input_data + i * data_size, (float *)fl_lenet_I0 + idx * data_size, data_size * sizeof(float));
      label_idx = *(reinterpret_cast<int *>(fl_lenet_I1) + idx);
    }
    labels[i * num_classes + label_idx] = 1.0;  // Model expects labels in onehot representation
    labels_vec.push_back(label_idx);
  }
  return labels_vec;
}

mindspore::tensor::MSTensor *SearchOutputsForSize(mindspore::session::TrainSession *train_session, size_t size) {
  auto outputs = train_session->GetOutputs();
  for (auto it = outputs.begin(); it != outputs.end(); ++it) {
    if (it->second->ElementsNum() == size) return it->second;
  }
  MS_LOG(ERROR) << "Model does not have an output tensor with size:" << size;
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
mindspore::session::TrainSession *GetSession(const std::string &ms_file, bool train_mode) {
  // create model file
  mindspore::lite::Context context;
  context.device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context.thread_num_ = 1;
  return mindspore::session::TrainSession::CreateSession(ms_file, &context, train_mode);
}

float CalculateAccuracy(mindspore::session::TrainSession *session, const std::vector<int> &labels) {
  session->Eval();
  session->RunGraph();
  auto inputs = session->GetInputs();
  auto batch_size = inputs[1]->shape()[0];
  auto num_of_class = inputs[1]->shape()[1];
  auto outputsv = SearchOutputsForSize(session, batch_size * num_of_class);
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
  return accuracy / batch_size;
}

// net inference function
float fl_lite_Inference(const std::string &ms_file, int batch_num) {
  auto session = GetSession(ms_file, false);
  char *origin_input[] = {fl_lenet_I0, fl_lenet_I1};
  auto labels = FillInputData(session, batch_num, 0, true);
  ;
  auto infer_acc = CalculateAccuracy(session, labels);
  std::cout << "inference acc is:" << infer_acc << std::endl;
  fl_lenet_I0 = origin_input[0];
  fl_lenet_I1 = origin_input[1];
  return infer_acc;
}

// net training function
int fl_lite_Train(const std::string &ms_file, const int batch_num, const int iterations) {
  auto session = GetSession(ms_file, true);
  if (iterations <= 0) {
    MS_LOG(ERROR) << "error iterations or epoch!, epoch:"
                  << ", iterations" << iterations;
    return mindspore::lite::RET_ERROR;
  }
  MS_LOG(INFO) << "total iterations :" << iterations << "batch_num:" << batch_num;
  char *origin_input[] = {fl_lenet_I0, fl_lenet_I1};
  for (int j = 0; j < iterations / batch_num; ++j) {
    float sum_loss_per_epoch = 0.0f;
    float sum_acc_per_epoch = 0.0f;
    for (int k = 0; k < batch_num; ++k) {
      auto lables = FillInputData(session, batch_num, k, true);
      session->RunGraph(nullptr, nullptr);
      sum_loss_per_epoch += GetLoss(session);
      sum_acc_per_epoch += CalculateAccuracy(session, lables);
      session->Train();
    }
    std::cout << "epoch "
              << "[" << j << "]"
              << ",mean Loss " << sum_loss_per_epoch / batch_num << ",train acc " << sum_acc_per_epoch / batch_num
              << std::endl;
  }
  session->SaveToFile(ms_file);
  fl_lenet_I0 = origin_input[0];
  fl_lenet_I1 = origin_input[1];
  return mindspore::lite::RET_OK;
}

int fl_lite_UpdateFeatures(const std::string &update_ms_file, TrainFeatureParam *new_features, int size) {
  auto train_session = GetSession(update_ms_file, false);
  auto status = train_session->UpdateFeatureMaps(update_ms_file, new_features, size);
  if (status != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "update model feature map failed" << update_ms_file;
  }
  delete train_session;
  return status;
}

int fl_lite_GetFeatures(const std::string &update_ms_file, mindspore::session::TrainFeatureParam ***feature,
                        int *size) {
  auto train_session = GetSession(update_ms_file, false);
  std::vector<mindspore::session::TrainFeatureParam *> new_features;
  auto status = train_session->GetFeatureMaps(&new_features);
  if (status != mindspore::lite::RET_OK) {
    MS_LOG(ERROR) << "get model feature map failed" << update_ms_file;
    delete train_session;
    return mindspore::lite::RET_ERROR;
  }
  *feature = new (std::nothrow) TrainFeatureParam *[new_features.size()];
  if (*feature == nullptr) {
    MS_LOG(ERROR) << "create features failed";
    delete train_session;
    return mindspore::lite::RET_ERROR;
  }
  for (int i = 0; i < new_features.size(); i++) {
    (*feature)[i] = new_features[i];
  }
  *size = new_features.size();
  delete train_session;
  return mindspore::lite::RET_OK;
}

std::string RealPath(const char *path) {
  if (path == nullptr) {
    MS_LOG(ERROR) << "path is nullptr";
    return "";
  }
  if ((strlen(path)) >= PATH_MAX) {
    MS_LOG(ERROR) << "path is too long";
    return "";
  }
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "new resolved_path failed";
    return "";
  }
#ifdef _WIN32
  char *real_path = _fullpath(resolved_path.get(), path, 1024);
#else
  char *real_path = realpath(path, resolved_path.get());
#endif
  if (real_path == nullptr || strlen(real_path) == 0) {
    MS_LOG(ERROR) << "file path is not valid : " << path;
    return "";
  }
  std::string res = resolved_path.get();
  return res;
}

char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    MS_LOG(ERROR) << "file is nullptr";
    return nullptr;
  }
  //  MS_ASSERT(size != nullptr);
  std::string real_path = RealPath(file);
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return nullptr;
  }

  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << " open failed";
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char[]> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "malloc buf failed, file: " << real_path;
    ifs.close();
    return nullptr;
  }
  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

// Set input tensors.
int fl_lite_SetInputs(const std::string &files, int num) {
  std::vector<std::string> res;
  if (files.empty()) {
    MS_LOG(ERROR) << "files empty";
    return -1;
  }
  std::string pattern = ",";
  std::string strs = files + pattern;
  size_t pos = strs.find(pattern);
  while (pos != strs.npos) {
    std::string temp = strs.substr(0, pos);
    res.push_back(temp);
    strs = strs.substr(pos + 1, strs.size());
    pos = strs.find(pattern);
  }
  if (res.size() != 2) {
    MS_LOG(ERROR) << "res size not equal 2";
    return -1;
  }
  for (int i = 0; i < 2; i++) {
    size_t size;
    char *bin_buf = ReadFile(res[i].c_str(), &size);
    if (bin_buf == nullptr) {
      MS_LOG(ERROR) << "ReadFile return nullptr";
      return mindspore::lite::RET_ERROR;
    }
    if (i == 0) {
      fl_lenet_I0 = bin_buf;
    }
    if (i == 1) {
      fl_lenet_I1 = bin_buf;
    }
  }
  return 0;
}
