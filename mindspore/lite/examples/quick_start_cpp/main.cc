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
std::vector<std::vector<mindspore::MSTensor> > inputs_v;
std::vector<std::vector<mindspore::MSTensor> > outputs_v;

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
    GenerateRandomData<float>(tensor.DataSize(), input_data, std::uniform_real_distribution<float>(0.1f, 1.0f));
  }
  return mindspore::kSuccess;
}

int CreateModel(std::string model_path) {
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

  // Create and init context, add CPU device info
  auto context = std::make_shared<mindspore::Context>();
  if (context == nullptr) {
    delete[](model_buf);
    std::cerr << "New context failed." << std::endl;
    return -1;
  }
  auto &device_list = context->MutableDeviceInfo();
  auto device_info = std::make_shared<mindspore::CPUDeviceInfo>();
  if (device_info == nullptr) {
    delete[](model_buf);
    std::cerr << "New CPUDeviceInfo failed." << std::endl;
    return -1;
  }
  device_list.push_back(device_info);

  // Create model
  auto model = new (std::nothrow) mindspore::Model();
  if (model == nullptr) {
    delete[](model_buf);
    std::cerr << "New Model failed." << std::endl;
    return -1;
  }
  // Build model
  auto build_ret = model->Build(model_buf, size, mindspore::kMindIR, context);
  delete[](model_buf);
  if (build_ret != mindspore::kSuccess) {
    delete model;
    std::cerr << "Build model error " << build_ret << std::endl;
    return -1;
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
                 std::vector<mindspore::MSTensor> &outputs, std::promise<int> &promiseObj) {
  auto ret = model->Predict(inputs, &outputs);
  promiseObj.set_value(int(ret));
}

int QuickStart(int argc, const char **argv) {
  if (argc < 4) {
    std::cerr << "[Model file] and [loop count] and [parallel count] must be provided.\n";
    return -1;
  }
  int paralleCount;
  int loopCount;
  sscanf(argv[3], "%d", &paralleCount);
  sscanf(argv[2], "%d", &loopCount);
  for (int i = 0; i < paralleCount; ++i) {
    auto ret = CreateModel(RealPath(argv[1]));
    if (ret != mindspore::kSuccess) {
      std::cerr << "create model:" << i << " error " << ret << std::endl;
      return -1;
    }
  }
  std::vector<float> times;
  for (int i = 0; i < loopCount; ++i) {
    auto start_time = GetTimeUs();
    // Model Predict
    std::vector<std::promise<int> > promises;
    std::vector<std::future<int> > futures;
    for (int j = 0; j < paralleCount; ++j) {
      promises.push_back(std::promise<int> ());
      futures.push_back(std::future<int> (promises[j].get_future()));
    }
    std::vector<std::thread> th;
    for (int j = 0; j < paralleCount; ++j) {
      th.push_back(
        std::thread(MyModelImpl, models[j], std::ref(inputs_v[j]), std::ref(outputs_v[j]), std::ref(promises[j])));
    }
    for (int j = 0; j < paralleCount; ++j) {
      th[j].join();
    }
    bool success = true;
    for (int j = 0; j < paralleCount; ++j) {
      if (futures[j].get() != 0) {
        success = false;
        std::cout << "failed in thread [" << j << "] in loopCount [" << i << std::endl;
      }
    }
    if (!success) {
      std::cout << "error in loopCount [" << i << "]" << std::endl;
      return -1;
    }
    auto end_time = GetTimeUs();
    auto res = (end_time - start_time) / 1000.0f;
    times.push_back(res);
    std::cout << i << "th predict time is [" << res << "]ms" << std::endl;
  }
  sort(times.begin(), times.end());
  std::cout << "P95 predict time is " << times[loopCount * 0.95] << std::endl;
  // Delete model.
  for (auto &model : models) delete model;
  return mindspore::kSuccess;
}

int main(int argc, const char **argv) { return QuickStart(argc, argv); }
