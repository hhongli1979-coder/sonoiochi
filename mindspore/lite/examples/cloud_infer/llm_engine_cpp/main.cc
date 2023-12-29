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

#include <algorithm>
#include <iostream>
#include <fstream>
#include <memory>
#include "include/api/llm_engine.h"
#include "include/api/status.h"
#include "include/api/types.h"

struct InputInfo {
  mindspore::DataType data_type;
  std::vector<int64_t> shape;
  const void *buffer;
  size_t buffer_len;
};

int QuickStart() {
  uint64_t cluster_id = 0;
  mindspore::LLMEngine llm_engine(mindspore::LLMRole::kLLMRolePrompt, cluster_id, "manual");
  // Init LLMEngine
  std::vector<std::string> model_paths = {};  // model path init
  std::map<std::string, std::string> options;
  std::string postprocess_model_path;
  auto ms_ret = llm_engine.Init(model_paths, options, postprocess_model_path);
  if (ms_ret != mindspore::kSuccess) {
    std::cerr << "Build model error " << ms_ret << std::endl;
    return -1;
  }
  mindspore::LLMReq llm_req;
  llm_req.req_id = 0;
  llm_req.decoder_cluster_id = 0;
  llm_req.prompt_cluster_id = 0;
  llm_req.prompt_length = 4096;
  std::vector<InputInfo> input_infos;
  std::vector<mindspore::MSTensor> inputs;
  for (auto &item : input_infos) {
    auto input0 =
      mindspore::MSTensor::CreateRefTensor("", item.data_type, item.shape, item.buffer, item.buffer_len, false);
    if (input0 == nullptr) {
      std::cerr << "Failed to create input tensor" << std::endl;
      return -1;
    }
    inputs.push_back(*input0);
    delete input0;
  }

  std::vector<mindspore::MSTensor> outputs;
  auto predict_ret = llm_engine.Predict(llm_req, inputs, &outputs);
  if (predict_ret != mindspore::kSuccess) {
    std::cerr << "Predict error " << predict_ret << std::endl;
    return -1;
  }

  // Print Output Tensor Data.
  constexpr int kNumPrintOfOutData = 50;
  for (auto &tensor : outputs) {
    std::cout << "tensor name is:" << tensor.Name() << " tensor size is:" << tensor.DataSize()
              << " tensor elements num is:" << tensor.ElementNum() << std::endl;
    auto out_data = reinterpret_cast<const float *>(tensor.Data().get());
    std::cout << "output data is:";
    for (int i = 0; i < tensor.ElementNum() && i <= kNumPrintOfOutData; i++) {
      std::cout << out_data[i] << " ";
    }
    std::cout << std::endl;
  }
  return 0;
}

int main(int argc, const char **argv) { return QuickStart(); }
