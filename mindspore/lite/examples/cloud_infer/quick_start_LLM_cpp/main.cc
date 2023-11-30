/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <algorithm>
#include <random>
#include <iostream>
#include <memory>
#include "include/api/model.h"
#include "include/api/model_group.h"
#include "include/api/context.h"
#include "include/api/status.h"
#include "include/api/types.h"

template <typename T, typename Distribution>
void GenerateRandomData(int size, void *data, Distribution distribution) {
  std::mt19937 random_engine;
  int elements_num = size / sizeof(T);
  (void)std::generate_n(static_cast<T *>(data), elements_num,
                        [&distribution, &random_engine]() { return static_cast<T>(distribution(random_engine)); });
}

int GenerateInputDataWithRandom(std::vector<mindspore::MSTensor> inputs) {
  for (auto tensor : inputs) {
    auto input_data = tensor.MutableData();
    if (input_data == nullptr) {
      std::cerr << "MallocData for inTensor failed." << std::endl;
      return -1;
    }
    GenerateRandomData<float>(tensor.DataSize(), input_data, std::uniform_real_distribution<float>(0.1f, 1.0f));
  }
  return 0;
}

int QuickStart(int argc, const char **argv) {
  if (argc < 5) {
    std::cerr << "Model file must be provided.\n";
    return -1;
  }
  // Read model file.
  std::string full_model_path = argv[1];
  if (full_model_path.empty()) {
    std::cerr << "Model path " << full_model_path << " is invalid.";
    return -1;
  }
  std::string inc_model_path = argv[2];
  if (inc_model_path.empty()) {
    std::cerr << "Model path " << full_model_path << " is invalid.";
    return -1;
  }

  std::string full_model_config_file = argv[3];
  if (inc_model_path.empty()) {
    std::cerr << "full model config file : " << full_model_config_file << " is invalid.";
    return -1;
  }
  std::string inc_model_config_file = argv[4];
  if (inc_model_path.empty()) {
    std::cerr << "increase model config file : " << inc_model_config_file << " is invalid.";
    return -1;
  }

  // Create and init context, add ascend device info
  auto context = std::make_shared<mindspore::Context>();
  if (context == nullptr) {
    std::cerr << "New context failed." << std::endl;
    return -1;
  }
  auto &device_list = context->MutableDeviceInfo();
  auto device_info = std::make_shared<mindspore::AscendDeviceInfo>();
  if (device_info == nullptr) {
    std::cerr << "New AscendDeviceInfo failed." << std::endl;
    return -1;
  }
  device_info->SetDeviceID(0);
  device_info->SetProvider("ge");
  device_list.push_back(device_info);

  // init ModelGroup
  auto model_group = mindspore::ModelGroup(mindspore::ModelGroupFlag::kShareWeight);
  mindspore::Model full_model;
  mindspore::Model inc_model;
  auto add_model_ret = model_group.AddModel({full_model, inc_model});
  if (add_model_ret != mindspore::kSuccess) {
    std::cerr << "ModelGroup Add model failed, " << add_model_ret << std::endl;
    return -1;
  }

  // Build full model
  auto ret_full_load_config = full_model.LoadConfig(full_model_config_file);
  if (ret_full_load_config != mindspore::kSuccess) {
    std::cerr << "fll model LoadConfig error " << ret_full_load_config << std::endl;
    return -1;
  }
  auto full_build_ret = full_model.Build(full_model_path, mindspore::kMindIR, context);
  if (full_build_ret != mindspore::kSuccess) {
    std::cerr << "full model build error " << full_build_ret << std::endl;
    return -1;
  }
  // build inc model
  auto ret_inc_load_config = inc_model.LoadConfig(inc_model_config_file);
  if (ret_inc_load_config != mindspore::kSuccess) {
    std::cerr << "increase model LoadConfig error " << ret_inc_load_config << std::endl;
    return -1;
  }
  auto inc_build_ret = inc_model.Build(inc_model_path, mindspore::kMindIR, context);
  if (inc_build_ret != mindspore::kSuccess) {
    std::cerr << "increase model build error " << inc_build_ret << std::endl;
    return -1;
  }

  // get inputs
  auto full_inputs = full_model.GetInputs();
  auto inc_inputs = inc_model.GetInputs();

  // Model Predict
  std::vector<mindspore::MSTensor> full_outputs;
  auto full_predict_ret = full_model.Predict(full_inputs, &full_outputs);
  if (full_predict_ret != mindspore::kSuccess) {
    std::cerr << "full model predict error " << full_predict_ret << std::endl;
    return -1;
  }
  printf("full model predict success.\n");
  std::vector<mindspore::MSTensor> inc_outputs;
  auto inc_predict_ret = full_model.Predict(full_inputs, &inc_outputs);
  if (inc_predict_ret != mindspore::kSuccess) {
    std::cerr << "increase predict error " << inc_predict_ret << std::endl;
    return -1;
  }
  printf("increase model predict success.\n");
  printf("all model predict success.\n");
  return 0;
}

int main(int argc, const char **argv) { return QuickStart(argc, argv); }
