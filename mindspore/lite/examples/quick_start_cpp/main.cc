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
#include <random>
#include <iostream>
#include <fstream>
#include <cstring>
#include <memory>
#include <future>
#include <chrono>
#include <functional>
#include <vector>
#include <thread>
#include "include/api/model.h"
#include "include/api/context.h"
#include "include/api/status.h"
#include "include/api/types.h"
namespace {
constexpr int kNumPrintOfOutData = 50;
std::vector<mindspore::Model *> models;
std::vector<std::vector<mindspore::MSTensor>> inputs_v;
std::vector<std::vector<mindspore::MSTensor>> outputs_v;

const int USEC = 1000000;
const int MSEC = 1000;
uint64_t GetTimeUs() {
#ifdef SUPPORT_MSVC
  const int sec_to_us = 1000000;
  LARGE_INTEGER cur_time, frequency;
  QueryPerformanceCounter(&cur_time);
  QueryPerformanceFrequency(&frequency);
  uint64_t sec = cur_time.QuadPart / frequency.QuadPart;
  uint64_t usec = (cur_time.QuadPart % frequency.QuadPart) * sec_to_us / frequency.QuadPart;
  return sec * sec_to_us + usec;
#else
  struct timespec ts = {0, 0};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0;
  }
  // USECS_IN_SEC *NSECS_IN_USEC;
  auto ret_val = static_cast<uint64_t>((ts.tv_sec * USEC) + (ts.tv_nsec / MSEC));
  return ret_val;
#endif
}

}  // namespace
std::string RealPath(const char *path) {
  const size_t max = 4096;
  if (path == nullptr) {
    std::cerr << "path is nullptr" << std::endl;
    return "";
  }
  if ((strlen(path)) >= max) {
    std::cerr << "path is too long" << std::endl;
    return "";
  }
  auto resolved_path = std::make_unique<char[]>(max);
  if (resolved_path == nullptr) {
    std::cerr << "new resolved_path failed" << std::endl;
    return "";
  }
#ifdef _WIN32
  char *real_path = _fullpath(resolved_path.get(), path, 1024);
#else
  char *real_path = realpath(path, resolved_path.get());
#endif
  if (real_path == nullptr || strlen(real_path) == 0) {
    std::cerr << "file path is not valid : " << path << std::endl;
    return "";
  }
  std::string res = resolved_path.get();
  return res;
}

char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    std::cerr << "file is nullptr." << std::endl;
    return nullptr;
  }

  std::ifstream ifs(file, std::ifstream::in | std::ifstream::binary);
  if (!ifs.good()) {
    std::cerr << "file: " << file << " is not exist." << std::endl;
    return nullptr;
  }

  if (!ifs.is_open()) {
    std::cerr << "file: " << file << " open failed." << std::endl;
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char[]> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    std::cerr << "malloc buf failed, file: " << file << std::endl;
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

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
    if (tensor.DataType() == mindspore::DataType::kNumberTypeInt32) {
      GenerateRandomData<int>(tensor.DataSize(), input_data, std::uniform_int_distribution<int>(0, 1));
    } else {
      GenerateRandomData<float>(tensor.DataSize(), input_data, std::uniform_real_distribution<float>(0.1f, 1.0f));
    }
  }
  return mindspore::kSuccess;
}

int CreateModel(const char *model_buf, size_t size, std::vector<std::vector<int64_t>> &resize_dims, int bind_core,
                int num_threads, int cpu_index) {
  // Create and init context, add CPU device info
  auto context = std::make_shared<mindspore::Context>();
  if (context == nullptr) {
    std::cerr << "New context failed." << std::endl;
    return -1;
  }
  context->SetThreadNum(num_threads);
  if (bind_core != 0) {
     context->SetThreadAffinity(bind_core);
//    std::vector<int> core_list;
//    for (int i = 0; i < num_threads; ++i) {
//      core_list.push_back(i + cpu_index);
//    }
//    context->SetThreadAffinity(core_list);
  }
  auto &device_list = context->MutableDeviceInfo();
  auto device_info = std::make_shared<mindspore::CPUDeviceInfo>();
  if (device_info == nullptr) {
    std::cerr << "New CPUDeviceInfo failed." << std::endl;
    return -1;
  }
  device_list.push_back(device_info);

  // Create model
  auto model = new (std::nothrow) mindspore::Model();
  if (model == nullptr) {
    std::cerr << "New Model failed." << std::endl;
    return -1;
  }
  // Build model
  auto build_ret = model->Build(model_buf, size, mindspore::kMindIR, context);
  if (build_ret != mindspore::kSuccess) {
    delete model;
    std::cerr << "Build model error " << build_ret << std::endl;
    return -1;
  }
  if (resize_dims.size() != 0) {
    for (int i = 0; i < resize_dims.size(); ++i) {
      for (int j = 0; j < resize_dims[i].size(); ++j) {
        std::cout << resize_dims[i][j] << " ";
      }
      std::cout << std::endl;
    }
    auto ret = model->Resize(model->GetInputs(), resize_dims);
    if (int(ret) != 0) {
      std::cout << "Input tensor resize failed.";
      return -1;
    }
  }
  models.emplace_back(model);

  // Get Input
  auto inputs = model->GetInputs();
  // Generate random data as input data.
  auto ret = GenerateInputDataWithRandom(inputs);
  if (ret != mindspore::kSuccess) {
    delete model;
    std::cerr << "Generate Random Input Data failed." << std::endl;
    return -1;
  }
  inputs_v.emplace_back(inputs);

  // Get Output
  auto outputs = model->GetOutputs();
  outputs_v.emplace_back(outputs);
  return 0;
}

void MyModelImpl(mindspore::Model *model, std::vector<mindspore::MSTensor> &inputs,
                 std::vector<mindspore::MSTensor> &outputs, std::promise<int> &promiseObj, int modelPredictCount) {
  auto start_time = GetTimeUs();
  //  for (int i = 0; i < modelPredictCount; ++i) {
  auto ret = model->Predict(inputs, &outputs);
  //    if (ret != 0) {
  //      promiseObj.set_value(int(ret));
  //      return;
  //    }
  //  }
  //  auto end_time = GetTimeUs();
  //  auto res = (end_time - start_time) / 1000.0f / modelPredictCount;
  //  std::cout << "-------------" << res << std::endl;
  promiseObj.set_value(int(ret));
}

int ParalleRunImlp(int batchCount, int index, std::promise<float> &promiseObj,
                   std::vector<std::vector<mindspore::MSTensor>> &inputs_v,
                   std::vector<std::vector<mindspore::MSTensor>> &outputs_v, std::vector<mindspore::Model *> &models,
                   int modelPredictCount) {
  auto start_time = GetTimeUs();
  // Model Predict
  std::vector<std::promise<int>> promises;
  std::vector<std::future<int>> futures;
  for (int j = 0; j < batchCount; ++j) {
    promises.push_back(std::promise<int>());
    futures.push_back(std::future<int>(promises[j].get_future()));
  }
  std::vector<std::thread> th;
  for (int j = 0; j < batchCount; ++j) {
    th.push_back(std::thread(MyModelImpl, models[index + j], std::ref(inputs_v[index + j]),
                             std::ref(outputs_v[index + j]), std::ref(promises[j]), modelPredictCount));
  }
  for (int j = 0; j < batchCount; ++j) {
    th[j].join();
  }
  bool success = true;
  for (int j = 0; j < batchCount; ++j) {
    if (futures[j].get() != 0) {
      success = false;
      std::cout << "failed in batch thread [" << j << "] in paralle thread [" << index / batchCount << std::endl;
    }
  }
  if (!success) {
    std::cout << "error in paralle thread [" << index / batchCount << "]" << std::endl;
    return -1;
  }
  auto end_time = GetTimeUs();
  auto res = (end_time - start_time) / 1000.0f;
  promiseObj.set_value(float(res));
}

std::vector<std::string> StrSplit(const std::string &str, const std::string &pattern) {
  if (str.empty()) {
    std::cerr << "string is empty" << std::endl;
    return {};
  }
  std::string::size_type pos;
  std::vector<std::string> result;
  std::string tmpStr(str + pattern);
  std::string::size_type size = tmpStr.size();

  for (std::string::size_type i = 0; i < size; i++) {
    pos = tmpStr.find(pattern, i);
    if (pos < size) {
      std::string s = tmpStr.substr(i, pos - i);
      result.push_back(s);
      i = pos + pattern.size() - 1;
    }
  }
  return result;
}

void InitResizeDimsList(std::vector<std::vector<int64_t>> &resize_dims, std::string &content) {
  std::vector<int64_t> shape;
  auto shape_strs = StrSplit(content, std::string(":"));
  for (const auto &shape_str : shape_strs) {
    shape.clear();
    auto dim_strs = StrSplit(shape_str, std::string(","));
    std::cout << "Resize Dims: ";
    for (const auto &dim_str : dim_strs) {
      std::cout << dim_str << " ";
      shape.emplace_back(static_cast<int>(std::stoi(dim_str)));
    }
    std::cout << std::endl;
    resize_dims.emplace_back(shape);
  }
}

int QuickStart(int argc, const char **argv) {
  std::cout << "please input [model file] and [paralle count] and [batch paralle count] and [model predict count] and "
               "[model num threads] and [bind_core] and [inputShapes]";
  if (argc < 4) {
    std::cerr << "[model file] and [paralle count] and [batch paralle count] must be provided.\n";
    return -1;
  }
  int batchCount;
  int paralleCount;
  int modelPredictCount;
  int bind_core = 0;
  int num_threads = 1;
  std::string model_path = argv[1];
  sscanf(argv[3], "%d", &batchCount);
  sscanf(argv[2], "%d", &paralleCount);
  if (argc >= 5) {
    sscanf(argv[4], "%d", &modelPredictCount);
  }
  if (argc >= 6) {
    sscanf(argv[5], "%d", &num_threads);
  }
  if (argc >= 7) {
    sscanf(argv[6], "%d", &bind_core);
  }
  std::vector<std::vector<int64_t>> resize_dims;
  if (argc >= 8) {
    std::string str = argv[7];
    InitResizeDimsList(resize_dims, str);
  }
  std::cout << "paralleCount:" << paralleCount << " batchCount:" << batchCount
            << " modelPredictCount:" << modelPredictCount << " num_threads:" << num_threads
            << " bind_core:" << bind_core << std::endl;
  int count = batchCount * paralleCount;
  // Read model file.
  if (model_path.empty()) {
    std::cerr << "Model path " << model_path << " is invalid.";
    return -1;
  }
  size_t size = 0;
  char *model_buf = ReadFile(model_path.c_str(), &size);
  if (model_buf == nullptr) {
    std::cerr << "Read model file failed." << std::endl;
    return -1;
  }
  for (int i = 0; i < count; ++i) {
    auto ret = CreateModel(model_buf, size, resize_dims, bind_core, num_threads, i * num_threads);
    if (ret != mindspore::kSuccess) {
      delete model_buf;
      std::cerr << "create model:" << i << " error " << ret << std::endl;
      return -1;
    }
  }
  delete model_buf;
  std::vector<std::promise<float>> parallePromises;
  std::vector<std::future<float>> paralleFutures;
  for (int j = 0; j < paralleCount; ++j) {
    parallePromises.push_back(std::promise<float>());
    paralleFutures.push_back(std::future<float>(parallePromises[j].get_future()));
  }
  std::vector<std::thread> paralleThread;
  std::vector<float> runTimes;
  for (int i = 0; i < paralleCount; ++i) {
    paralleThread.push_back(std::thread(ParalleRunImlp, batchCount, i * batchCount, std::ref(parallePromises[i]),
                                        std::ref(inputs_v), std::ref(outputs_v), std::ref(models), modelPredictCount));
  }

  for (int i = 0; i < paralleCount; ++i) {
    paralleThread[i].join();
  }
  for (int i = 0; i < paralleCount; ++i) {
    auto runtime = paralleFutures[i].get();
    runTimes.push_back(runtime);
    std::cout << i << "th predict time is [" << runtime << "]ms" << std::endl;
  }
  sort(runTimes.begin(), runTimes.end());
  std::cout << "P95 predict time is " << runTimes[paralleCount * 0.95 - 1] << std::endl;
  // Delete model.
  for (auto &model : models) delete model;
  return mindspore::kSuccess;
}

int main(int argc, const char **argv) { return QuickStart(argc, argv); }
