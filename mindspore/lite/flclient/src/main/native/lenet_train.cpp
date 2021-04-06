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
#include "lenet_train.h"
#include "util.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include "include/errorcode.h"
#include "src/common/log_adapter.h"
#include <climits>

static char *fl_lenet_I0 = 0;
static char *fl_lenet_I1 = 0;
static int input_size = 0;
static int batch_num = 0;
#define LENET_LABEL_CLASS 62
std::vector<int> FillLenetInput(mindspore::session::TrainSession *train_session, int batch_idx,int train_mode=true) {
  std::vector<int> labels_vec;
  auto inputs = train_session->GetInputs();
  int batch_size = inputs[0]->shape()[0];
  int data_size = inputs[0]->ElementsNum() / batch_size;
  int num_classes = inputs[1]->shape()[1];
  float* input_data = reinterpret_cast<float *>(inputs.at(0)->MutableData());
  auto labels = reinterpret_cast<float *>(inputs.at(1)->MutableData());
  std::fill(labels, labels + inputs.at(1)->ElementsNum(), 0.f);
  int label_idx = 0;
  for (int i = 0; i < batch_size; i++) {
    std::memcpy(input_data + i * data_size,
                (float *)fl_lenet_I0 + +batch_idx * inputs[0]->ElementsNum() + i * data_size,
                data_size * sizeof(float));
    if(train_mode) {
      label_idx = *(reinterpret_cast<int *>(fl_lenet_I1) + batch_idx * batch_size + i);
      labels[i * num_classes + label_idx] = 1.0;  // Model expects labels in onehot representation
      labels_vec.push_back(label_idx);
    }
  }
  return labels_vec;
}


// net inference function
float InferLenet(TrainSession *session) {
  auto labels = FillLenetInput(session,0);
  auto infer_acc = CalculateAccuracy(session,labels,LENET_LABEL_CLASS);
  std::cout << "inference acc is:" << infer_acc << std::endl;
  return infer_acc;
}

// net inference function
std::vector<int> GetLenetInferRes(TrainSession *session) {
  (void)FillLenetInput(session,0,false);
  return GetInferResult(session,LENET_LABEL_CLASS);
}

// net training function
int TrainLenet(TrainSession *session,const std::string &save_path,int batch_size,int epoches) {
  if (epoches <= 0) {
    MS_LOG(ERROR) << "error iterations or epoch!, epoch:"
                  << ", iterations" << epoches;
    return mindspore::lite::RET_ERROR;
  }
  batch_num = input_size/(session->GetInputs()[0]->ElementsNum() * sizeof(float));
  std::cout << "total train epoches :" << epoches << ",batch_num:" << batch_num<<std::endl;
  for (int j = 0; j < epoches; ++j) {
    float sum_loss_per_epoch = 0.0f;
    float sum_acc_per_epoch = 0.0f;
    for(int k=0;k<batch_num;++k) {
      auto lables = FillLenetInput(session,k);
      session->Train();
      session->RunGraph(nullptr, nullptr);
      sum_loss_per_epoch+=GetLoss(session);
      sum_acc_per_epoch += CalculateAccuracy(session,lables,LENET_LABEL_CLASS);
    }
    std::cout << "epoch " << "[" <<j<<"]" << ",mean Loss " << sum_loss_per_epoch/batch_num <<",train acc "<<  sum_acc_per_epoch/batch_num<<std::endl;
  }
  session->SaveToFile(save_path);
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
int SetLenetInputs(const std::string &input_data, const std::string &label_data) {
  size_t input0_size = 0;
  char *bin_buf = ReadFile(input_data.c_str(), &input0_size);
  if (bin_buf == nullptr) {
    MS_LOG(ERROR) << "ReadFile return nullptr";
    return -1;
  }
  fl_lenet_I0 = bin_buf;
  size_t input1_size = 0;
  bin_buf = ReadFile(label_data.c_str(), &input1_size);
  if (bin_buf == nullptr) {
    MS_LOG(ERROR) << "ReadFile return nullptr";
    return -1;
  }
  fl_lenet_I1 = bin_buf;
  input_size = input0_size;
  return input0_size;
}
void FreeLenetInput() {
  delete fl_lenet_I0;
  delete fl_lenet_I1;
}