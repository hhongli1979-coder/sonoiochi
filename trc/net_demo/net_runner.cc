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

#include <arpa/inet.h>
#include <assert.h>
#include <string.h>
#include <math.h>
#include <getopt.h>
#include <iostream>
#include <fstream>
#include <tuple>
#include <filesystem>
#include <map>
#include <cassert>
#include <cstring>
<<<<<<< HEAD
#include "include/train_session.h"
=======
#include "include/train/train_session.h"
>>>>>>> float16
#include "include/ms_tensor.h"
#include "include/context.h"
#include "./dataset.h"
#include "src/train/train_utils.h"

// Definition of callback function after forwarding operator.
bool after_callback(const std::vector<mindspore::tensor::MSTensor *> &after_inputs,
                    const std::vector<mindspore::tensor::MSTensor *> &after_outputs,
                    const mindspore::CallBackParam &call_param) {
  printf("%s\n", call_param.node_name.c_str());
  for (size_t i = 0; i < after_inputs.size(); i++) {
    int num2p = (after_inputs.at(i)->ElementsNum());
    printf("in%ld(%d): ", i, num2p);
    if (num2p > 10) num2p = 10;
    if (after_inputs.at(i)->data_type() == mindspore::kNumberTypeInt32) {
      auto d = reinterpret_cast<int *>(after_inputs.at(i)->MutableData());
      for (int j = 0; j < num2p; j++) printf("%d, ", d[j]);
    } else {
      auto d = reinterpret_cast<float *>(after_inputs.at(i)->MutableData());
      for (int j = 0; j < num2p; j++) printf("%f, ", d[j]);
    }
    printf("\n");
  }
  for (size_t i = 0; i < after_outputs.size(); i++) {
    auto d = reinterpret_cast<float *>(after_outputs.at(i)->MutableData());
    int num2p = (after_outputs.at(i)->ElementsNum());
    printf("ou%ld(%d): ", i, num2p);
    if (num2p > 10) num2p = 10;
    for (int j = 0; j < num2p; j++) printf("%f, ", d[j]);
    printf("\n");
  }
  return true;
}

class NetRunner {
 public:
  int eval();  // only for LiteSesssion
  int train();
  bool read_args(int argc, char *argv[]);
  bool inference_only() { return inference; }
<<<<<<< HEAD
=======
  bool save_inference() { return save_inference_; }
>>>>>>> float16
  NetRunner();
  ~NetRunner();

 private:
  void usage();
  int InitDB();
  std::vector<mindspore::tensor::MSTensor *> SearchOutputs(
    const char *str, std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>> map) const;
  mindspore::tensor::MSTensor *SearchOutputsForSize(mindspore::session::LiteSession *session, size_t size) const;
  std::vector<int> FillData(std::vector<mindspore::tensor::MSTensor *> inputs,
                            const std::vector<DataLabelTuple> &dataset, bool is_train_set = false) const;
  float CheckAccuracy(mindspore::session::LiteSession *session, int max_tests = -1) const;
  float CheckTrainAccuracy(mindspore::session::TrainSession *session, int max_tests = -1) const;
  void FigureInputs(std::vector<mindspore::tensor::MSTensor *> inputs);
<<<<<<< HEAD
=======
  mindspore::session::TrainSession *CreateSession(std::string fb_name, mindspore::lite::Context *context);
>>>>>>> float16

  DataSet ds;
  mindspore::lite::Context *context = nullptr;

  int epochs = 100;
  std::string fb_name = "hcdemo_train.fb";
  std::string backbone_fb_name = "";
  std::string data_dir;
  size_t data_size;
  size_t batch_size;
  int data_index = 0;
  int label_index = -1;
  int num_of_classes = 0;
  float const_data = 0;
  float const_flag = false;
  bool verbose = false;
  bool inference = false;
  bool transfer = false;
<<<<<<< HEAD
=======
  bool save_inference_ = false;
>>>>>>> float16
  int save_checkpoint = 0;
  int virtual_batch = -1;
};

NetRunner::~NetRunner() {
  if (context != nullptr) delete context;
}

NetRunner::NetRunner() {
  context = new mindspore::lite::Context;
  context->device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
  context->thread_num_ = 8;
}

void NetRunner::FigureInputs(std::vector<mindspore::tensor::MSTensor *> inputs) {
  assert(inputs.size() >= 1);
  if (inputs.size() == 2) {
    if (inputs[0]->Size() > inputs[1]->Size()) {
      data_index = 0;
      label_index = 1;
    } else {
      data_index = 1;
      label_index = 0;
    }
  }
  batch_size = inputs[data_index]->shape()[0];
  data_size = inputs[data_index]->Size() / batch_size;  // in bytes
}

mindspore::tensor::MSTensor *NetRunner::SearchOutputsForSize(mindspore::session::LiteSession *session,
                                                             size_t size) const {
  auto outputs = session->GetOutputs();  // session->GetOutputs();session->GetOutputs();
  for (auto it = outputs.begin(); it != outputs.end(); ++it) {
    if (it->second->ElementsNum() == size) return it->second;
  }
  std::cout << "Model does not have an output tensor with size " << size << std::endl;
  return nullptr;
}

std::vector<mindspore::tensor::MSTensor *> NetRunner::SearchOutputs(
  const char *str, std::unordered_map<std::string, std::vector<mindspore::tensor::MSTensor *>> map) const {
  for (const auto tuple : map) {
    if ((tuple.first).find(str) != std::string::npos) return tuple.second;
  }
  std::vector<mindspore::tensor::MSTensor *> empty_ret;
  return empty_ret;
}

std::vector<int> NetRunner::FillData(std::vector<mindspore::tensor::MSTensor *> inputs,
                                     const std::vector<DataLabelTuple> &dataset, bool is_test_set) const {
  std::vector<int> labels_vec;
  static unsigned int idx = 0;
  static unsigned int idx_train = 0;
  int total_size = dataset.size();
  char *data = reinterpret_cast<char *>(inputs.at(data_index)->MutableData());
  assert(total_size > 0);
  // is_test_set = true;
  int idx_db = 0;
  for (int i = 0; i < batch_size; i++) {
    if (is_test_set) {
      idx_db = (idx++) % total_size;
    } else {
      // idx_db = (idx_train++) % total_size;
      idx_db = rand() % total_size;
    }

    int label = 0;
    char *data_ = nullptr;
    if (!const_flag) {
      std::tie(data_, label) = dataset[idx_db];
      memcpy(data + i * data_size, data_, data_size);
    } else {
      float *float_data = reinterpret_cast<float *>(data);
      std::fill(float_data, float_data + batch_size * data_size / sizeof(float), const_data);
    }
    labels_vec.push_back(label);
  }

  if (label_index != -1) {
    if (inputs.at(label_index)->ElementsNum() == batch_size) {  // sparse
      auto labels = reinterpret_cast<int *>(inputs.at(label_index)->MutableData());
      for (int i = 0; i < batch_size; i++) labels[i] = labels_vec[i];
    } else {
      auto labels = reinterpret_cast<float *>(inputs.at(label_index)->MutableData());
      std::fill(labels, labels + inputs.at(label_index)->ElementsNum(), 0.f);
      for (int i = 0; i < batch_size; i++) labels[i * num_of_classes + labels_vec[i]] = 1.0;
    }
  }
  return labels_vec;
}

float NetRunner::CheckAccuracy(mindspore::session::LiteSession *session, int max_tests) const {
  float accuracy = 0.0;
  auto inputs = session->GetInputs();
  const std::vector<DataLabelTuple> test_set = ds.TestData();
  int tests = test_set.size() / batch_size;
  if (max_tests != -1 && max_tests < tests) tests = max_tests;
  for (int i = 0; i < tests; i++) {
    auto labels = FillData(inputs, test_set, (max_tests == -1));
    session->RunGraph();
    auto outputs = session->GetOutputs();
    if (inputs.at(label_index)->shape().size() == 1) {
      accuracy += mindspore::lite::CalculateSparseClassification(inputs.at(label_index), outputs.begin()->second);
    } else {
      accuracy += mindspore::lite::CalculateOneHotClassification(inputs.at(label_index), outputs.begin()->second);
    }
  }
  accuracy /= static_cast<float>(batch_size * tests);
  return accuracy;
}

float NetRunner::CheckTrainAccuracy(mindspore::session::TrainSession *session, int max_tests) const {
  session->Eval();
  float accuracy = CheckAccuracy(session, max_tests);
  session->Train();
  return accuracy;
}

int NetRunner::eval() {
  size_t fb_size = 0;
  auto fb = ReadFile(fb_name, &fb_size);
  assert(fb_size != 0);
  assert(fb != nullptr);
  auto session = mindspore::session::LiteSession::CreateSession(fb, fb_size, context);
  assert(nullptr != session);

  auto inputs = session->GetInputs();
  FigureInputs(inputs);
  std::cout << "data size: " << data_size << "\nbatch size: " << batch_size << "\n";

  InitDB();

  float acc = CheckAccuracy(session);
  printf("accuracy = %f\n", acc);
  delete session;
  return 0;
}

int NetRunner::InitDB() {
  database_type type = DS_OTHER;

  if (data_dir.find(std::string("cifar4")) != std::string::npos)
    type = DS_OTHER;
  else if (data_dir.find(std::string("cifar")) != std::string::npos)
    type = DS_CIFAR10_BINARY;
  else if (data_dir.find(std::string("mnist")) != std::string::npos)
    type = DS_MNIST_BINARY;

  if (data_size != 0) ds.SetExpectDataSize(data_size);
  int ret = ds.Init(data_dir, type);
  num_of_classes = ds.NumOfClasses();

  std::cout << "TestData size " << ds.TestData().size() << "\n";
  std::cout << "TrainData size " << ds.TrainData().size() << "\n";

  if (ds.TestData().size() == 0) {
    std::cout << "No relevant data was found in " << data_dir << std::endl;
    assert(ds.TestData().size() != 0);
  }

  return ret;
}

<<<<<<< HEAD
=======
mindspore::session::TrainSession *NetRunner::CreateSession(std::string fb_name, mindspore::lite::Context *context) {
  auto *model = mindspore::lite::Model::Import(fb_name.c_str());
  return mindspore::session::TrainSession::CreateSession(model, context);
}

>>>>>>> float16
int NetRunner::train() {
  mindspore::session::TrainSession *session = nullptr;
  if (transfer) {
    session = mindspore::session::TrainSession::CreateTransferSession(backbone_fb_name, fb_name, context, false);
  } else {
<<<<<<< HEAD
    session = mindspore::session::TrainSession::CreateSession(fb_name, context);
=======
    session = CreateSession(fb_name, context);
>>>>>>> float16
  }
  assert(nullptr != session);

  auto inputs = session->GetInputs();
  FigureInputs(inputs);
  std::cout << "data size: " << data_size << "\nbatch size: " << batch_size << "\n";
  InitDB();
  if (inputs[label_index]->shape().size() == 2 && num_of_classes != inputs[label_index]->shape()[1]) {
    int model_cls_num = inputs[label_index]->shape()[1];
    std::cout << "cls number mismatch:"
              << "db cls number=" << num_of_classes << " model cls number=" << model_cls_num << std::endl;
    num_of_classes = model_cls_num;
  }

  int num_of_mini_batch_in_epoch = floor(ds.TrainData().size() / batch_size);

  if (epochs > 0) {
    session->Train();
    session->SetupVirtualBatch(virtual_batch);
#if TEST_LEARNING_RATE
    session->SetLearningRate(0.0010);
#endif
    float min_loss = 2.;
    float max_acc = 0.;
    float last_loss_acc = min_loss;
    for (int i = 0; i < epochs; i++) {
      FillData(inputs, ds.TrainData());
      session->RunGraph(nullptr, verbose ? after_callback : nullptr);
      auto outputsv = SearchOutputsForSize(session, 1);  // Search for Loss which is a single value tensor
      if (outputsv != nullptr) {
        auto loss = reinterpret_cast<float *>(outputsv->MutableData());
        if (save_checkpoint != 0 && (i + 1) % save_checkpoint == 0) {
<<<<<<< HEAD
          session->SaveToFile(fb_name.substr(0, fb_name.find_last_of('.')) + "_trained_" + std::to_string(i + 1) +
                              ".ms");
=======
          //  session->SaveToFile(fb_name.substr(0, fb_name.find_last_of('.')) + "_trained_" + std::to_string(i + 1) +
          //                      ".ms");
>>>>>>> float16
        }
        if (i % 100 == 0) {
          printf("%d: Loss is %f [min=%f] max_acc=%f\n", i + 1, loss[0], (min_loss > loss[0]) ? loss[0] : min_loss,
                 max_acc);
        }
        if (min_loss > loss[0]) {
          min_loss = loss[0];
          if ((i > 9 * epochs / 10) || (last_loss_acc / min_loss >= 10)) {  // each time accuracy is increased by 5
            last_loss_acc = min_loss;
#if 1
            float acc = CheckTrainAccuracy(session, 10);
            if (max_acc < acc) max_acc = acc;
            printf("accuracy = %f max accuracy=%f\n", acc, max_acc);
#endif
          }
        }
      }
      if (((i + 1) % num_of_mini_batch_in_epoch) == 0) {
        float acc = CheckTrainAccuracy(session);
        printf("Epoch %d(mini batch %d) accuracy = %f\n", (i + 1) / num_of_mini_batch_in_epoch, i + 1, acc);
      }
    }
  }

  float acc = CheckTrainAccuracy(session);
  printf("accuracy = %f\n", acc);
  if (epochs > 0) {
<<<<<<< HEAD
    session->SaveToFile(fb_name.substr(0, fb_name.find_last_of('.')) + "_trained_" + std::to_string(epochs) + ".ms");
=======
    //   session->SaveToFile(fb_name.substr(0, fb_name.find_last_of('.')) + "_trained_" + std::to_string(epochs) +
    //   ".ms");
  }
  if (save_inference()) {
    session->ExportInference(fb_name + "_infer");
>>>>>>> float16
  }
  delete session;
  return 0;
}

void NetRunner::usage() {
  std::cout << "Usage: net_runner -f<flatbuffer_file> -e <num of training epochs>"
            << "-d <data_dir> -c <const value> -v (verbose) -i (run inference session)"
            << "-s <save checkpoint every X iterations> -B<backbone file (TL)>\n";
}

bool NetRunner::read_args(int argc, char *argv[]) {
  int opt;
<<<<<<< HEAD
  while ((opt = getopt(argc, argv, "B:f:e:d:s:ihc:v:b:")) != -1) {
=======
  while ((opt = getopt(argc, argv, "B:f:e:d:s:ihc:v:b:S")) != -1) {
>>>>>>> float16
    switch (opt) {
      case 'B':
        backbone_fb_name = std::string(optarg);
        transfer = true;
        break;
      case 'f':
        fb_name = std::string(optarg);
        break;
      case 'e':
        epochs = atoi(optarg);
        break;
      case 'd':
        data_dir = std::string(optarg);
        break;
      case 'c':
        const_data = atof(optarg);
        const_flag = true;
        epochs = 0;
        break;
      case 'v':
        verbose = true;
        break;
      case 'i':
        inference = true;
        break;
      case 's':
        save_checkpoint = atoi(optarg);
        break;
      case 'b':
        virtual_batch = atoi(optarg);
        break;
<<<<<<< HEAD
=======
      case 'S':
        save_inference_ = true;
        break;
>>>>>>> float16
      case 'h':
      default:
        usage();
        return false;
    }
  }
  return true;
}

int main(int argc, char **argv) {
  NetRunner nr;

  if (nr.read_args(argc, argv)) {
    if (nr.inference_only())
      nr.eval();
    else
      nr.train();
  } else {
    return -1;
  }
  return 0;
}
