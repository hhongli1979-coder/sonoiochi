/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#define __STDC_FORMAT_MACROS
#include <inttypes.h>
#undef __STDC_FORMAT_MACROS
#include <random>
#include <algorithm>
#include "benchmark/benchmark.h"
#include "common/image_utils.h"
#include "include/session.h"

namespace mindspore {
namespace minnie {
STATUS Benchmark::GenerateRandomData(size_t size, void *data) {
  MS_ASSERT(data != nullptr);
  char *castedData = static_cast<char *>(data);
  for (size_t i = 0; i < size; i++) {
    castedData[i] = char(i);
  }
  return RET_OK;
}

STATUS Benchmark::GenerateInputData() {
  for (Tensor *tensor : msInputs) {
    MS_ASSERT(tensor != nullptr);
    auto ret = tensor->MallocData();
    if (ret != RET_OK) {
      MS_LOGE("MallocData for inTensor failed %d", ret);
      return ret;
    }
    MS_ASSERT(tensor->GetData() != nullptr);
    auto tensorByteSize = tensor->GetDataSize();
    auto status = GenerateRandomData(tensorByteSize, tensor->GetData());
    if (status != RET_OK) {
      MS_LOGE("GenerateRandomData for inTensor failed %d", status);
      return status;
    }
  }
  return RET_OK;
}

void BenchmarkFlags::InitInputDataList() {
  char *input_list = (char *)this->inDataPath.c_str();
  char *cur_input;
  const char *split_c = ",";
  cur_input = strtok(input_list, split_c);
  while (cur_input) {
    input_data_list.emplace_back(cur_input);
    cur_input = strtok(nullptr, split_c);
  }
}

void BenchmarkFlags::InitResizeDimsList() {
  std::string content;
  content = this->resizeDimsIn;
  std::vector<int64_t> shape;
  auto shapeStrs = StringSplit(content, std::string(DELIM_COLON));
  for (const auto &shapeStr : shapeStrs) {
    shape.clear();
    auto dimStrs = StringSplit(shapeStr, std::string(DELIM_COMMA));
    std::cout << "Resize Dims: ";
    for (const auto &dimStr : dimStrs) {
      std::cout << dimStr << " ";
      shape.emplace_back(static_cast<int64_t>(std::stoi(dimStr)));
    }
    std::cout << std::endl;
    this->resizeDims.emplace_back(shape);
  }
}

STATUS Benchmark::LoadInput() {
  if (_flags->resizeDims.empty()) {
    msInputs = session->GetInput();
  } else {
    for (size_t i = 0; i < _flags->resizeDims.size(); i++) {
      auto &shape = _flags->resizeDims.at(i);
      auto *tensor = new Tensor(DataType_DT_FLOAT, shape, Format_NCHW, nullptr);
      msInputs.emplace_back(tensor);
    }
  }

  if (_flags->inDataPath.empty()) {
    auto status = GenerateInputData();
    if (status != RET_OK) {
      MS_LOGE("Generate input data error %d", status);
      return status;
    }
  } else {
    auto status = ReadInputFile();
    if (status != RET_OK) {
      MS_LOGE("ReadInputFile error, %d", status);
      return status;
    }
  }
  return RET_OK;
}

STATUS Benchmark::ReadInputFile() {
  if (msInputs.empty()) {
    return RET_OK;
  }

  if (this->_flags->inDataType == kImage) {
    Tensor *inTensor = msInputs.at(0);
    int cvFlags;
    if (inTensor->Channel() == 3) {
      cvFlags = 0;  // cv::IMREAD_COLOR;
    } else if (inTensor->Channel() == 1) {
      cvFlags = 1;  // cv::IMREAD_GRAYSCALE;
    } else {
      MS_LOGE("Image mode only support imgChannel == 1 or 3, imgChannel : %lld", (long long)inTensor->Channel());
      return RET_PARAM_INVALID;
    }
    // todo fill inTensor->GetData()
  } else {
    for (auto i = 0; i < _flags->input_data_list.size(); i++) {
      Tensor *cur_tensor = msInputs.at(i);
      MS_ASSERT(cur_tensor != nullptr);
      size_t size;
      char *binBuf = ReadFile(_flags->input_data_list[i].c_str(), &size);
      auto tensorDataSize = cur_tensor->GetDataSize();
      if (size != tensorDataSize) {
        MS_LOGE("Input binary file size error, required: %zu, in fact: %zu", tensorDataSize, size);
        return RET_ERROR;
      }
      cur_tensor->SetData(binBuf);
      binBuf = nullptr;
    }
  }
  return RET_OK;
}

// calibData is FP32
STATUS Benchmark::ReadCalibData() {
  const char *calibDataPath = _flags->calibDataPath.c_str();
  // read calib data
  std::ifstream inFile(calibDataPath);
  if (!inFile.good()) {
    MS_LOGE("file: %s is not exist", calibDataPath);
    return RET_PARAM_INVALID;
  }

  if (!inFile.is_open()) {
    MS_LOGE("file: %s open failed", calibDataPath);
    inFile.close();
    return RET_PARAM_INVALID;
  }

  std::string line;
  size_t shapeSize;
  size_t dim;

  MS_LOGI("Start reading calibData file");
  std::string tensorName;
  while (!inFile.eof()) {
    getline(inFile, line);
    std::stringstream stringLine1(line);
    dim = 0;
    stringLine1 >> tensorName >> dim;
    std::vector<size_t> dims;
    shapeSize = 1;
    for (size_t i = 0; i < dim; i++) {
      size_t tmpDim;
      stringLine1 >> tmpDim;
      dims.push_back(tmpDim);
      shapeSize *= tmpDim;
    }

    getline(inFile, line);
    std::stringstream stringLine2(line);
    std::vector<float> tensorData;
    for (size_t i = 0; i < shapeSize; i++) {
      float tmpData;
      stringLine2 >> tmpData;
      tensorData.push_back(tmpData);
    }

    auto *checkTensor = new CheckTensor(dims, tensorData);
    this->calibData.insert(std::make_pair(tensorName, checkTensor));
  }
  inFile.close();
  MS_LOGI("Finish reading calibData file");
  return RET_OK;
}

// tensorData need to be converter first
float Benchmark::CompareData(std::string &nodeName, std::vector<int64_t> msShape, float *msTensorData) {
  auto iter = this->calibData.find(nodeName);
  if (iter != this->calibData.end()) {
    std::vector<size_t> castedMSShape;
    size_t shapeSize = 1;
    for (int64_t dim : msShape) {
      castedMSShape.push_back(size_t(dim));
      shapeSize *= dim;
    }

    CheckTensor *calibTensor = iter->second;
    if (calibTensor->shape != castedMSShape) {
      std::ostringstream oss;
      oss << "Shape of mslite output(";
      for (auto dim : castedMSShape) {
        oss << dim << ",";
      }
      oss << ") and shape source model output(";
      for (auto dim : calibTensor->shape) {
        oss << dim << ",";
      }
      oss << ") are different";
      MS_LOGE("%s", oss.str().c_str());
      return -1;
    }

    float meanError = 0;
    size_t errorCount = 0;
    std::cout << "Data of node " << nodeName << " : ";
    for (size_t j = 0; j < shapeSize; j++) {
      if (j < 50) {
        std::cout << msTensorData[j] << " ";
      }
      auto tolerance = absoluteTolerance + relativeTolerance * fabs(calibTensor->data.at(j));
      auto absoluteError = fabs(msTensorData[j] - calibTensor->data.at(j));
      if (absoluteError > tolerance) {
        // just assume that atol = rtol
        meanError += absoluteError / (fabs(calibTensor->data.at(j)) + 1);
        errorCount++;
      }
    }
    std::cout << std::endl;
    if (meanError > 0.0f) {
      meanError /= errorCount;
    }

    if (meanError <= 0.0000001) {
      std::cout << "Mean bias of node " << nodeName << " : 0%" << std::endl;
    } else {
      std::cout << "Mean bias of node " << nodeName << " : " << meanError * 100 << "%" << std::endl;
    }
    return meanError;
  } else {
    MS_LOGI("%s is not in Source Model output", nodeName.c_str());
    return -1;
  }
}

STATUS Benchmark::CompareOutput(const std::map<NODE_ID, std::vector<Tensor *>> &msOutputs) {
  std::cout << "================ Comparing Output data ================" << std::endl;
  float totalBias = 0;
  int totalSize = 0;
  bool hasError = false;
  for (const auto &msOutput : msOutputs) {
    std::string nodeName = msOutput.first;
    auto tensors = msOutput.second;
    for (auto tensor : tensors) {
      MS_ASSERT(tensor->GetDataType() == DataType_DT_FLOAT);
      MS_ASSERT(tensor->GetData() != nullptr);
      float bias = CompareData(nodeName, tensor->GetDims(), static_cast<float *>(tensor->GetData()));
      if (bias >= 0) {
        totalBias += bias;
        totalSize++;
      } else {
        hasError = true;
        break;
      }
    }
  }

  if (!hasError) {
    float meanBias;
    if (totalSize != 0) {
      meanBias = totalBias / totalSize * 100;
    } else {
      meanBias = 0;
    }

    std::cout << "Mean bias of all nodes: " << meanBias << "%" << std::endl;
    std::cout << "=======================================================" << std::endl << std::endl;

    if (meanBias > this->_flags->accuracyThreshold) {
      MS_LOGE("Mean bias of all nodes is too big: %f%%", meanBias);
      return RET_ERROR;
    } else {
      return RET_OK;
    }
  } else {
    MS_LOGE("Error in CompareData");
    std::cout << "=======================================================" << std::endl << std::endl;
    return RET_ERROR;
  }
}

STATUS Benchmark::MarkPerformance() {
  MS_LOGI("Running warm up loops...");
  for (int i = 0; i < _flags->warmUpLoopCount; i++) {
    auto status = session->Run(msInputs);
    if (status != RET_OK) {
      MS_LOGE("Inference error %d", status);
      return status;
    }
    auto msOutputs = session->GetAllOutput();
    for (auto &msOutput : msOutputs) {
      for (auto &outputTensor : msOutput.second) {
        delete outputTensor;
      }
    }
    msOutputs.clear();
  }

  MS_LOGI("Running benchmark loops...");
  uint64_t timeMin = 1000000;
  uint64_t timeMax = 0;
  uint64_t timeAvg = 0;

  for (int i = 0; i < _flags->loopCount; i++) {
    session->BindThread(true);
    auto start = GetTimeUs();
    auto status = session->Run(msInputs);
    if (status != RET_OK) {
      MS_LOGE("Inference error %d", status);
      return status;
    }

    auto end = GetTimeUs();
    auto time = end - start;
    timeMin = std::min(timeMin, time);
    timeMax = std::max(timeMax, time);
    timeAvg += time;

    msOutputs = session->GetAllOutput();
    if (cleanData) {
      for (auto &msOutput : msOutputs) {
        for (auto &outputTensor : msOutput.second) {
          delete outputTensor;
        }
      }
      msOutputs.clear();
    }

    session->BindThread(false);
  }
  if (_flags->loopCount > 0) {
    timeAvg /= _flags->loopCount;
    MS_LOGI("CSV:%s:%d:%f:%f:%f\n", _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(),
            _flags->numThreads, timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);
    MS_LOGI("Modle = %s, numThreads = %d, MinRunTime = %f ms, MaxRuntime = %f ms, AvgRunTime = %f ms",
            _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(), _flags->numThreads,
            timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);

    printf("CSV:%s:%d:%f:%f:%f\n", _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(),
           _flags->numThreads, timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);
    printf("Modle = %s, numThreads = %d, MinRunTime = %f ms, MaxRuntime = %f ms, AvgRunTime = %f ms\n",
           _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1).c_str(), _flags->numThreads,
           timeMin / 1000.0f, timeMax / 1000.0f, timeAvg / 1000.0f);
  }
  return RET_OK;
}

STATUS Benchmark::MarkAccuracy() {
  MS_LOGI("MarkAccuracy");
  for (size_t i = 0; i < msInputs.size(); i++) {
    auto inData = reinterpret_cast<float *>(msInputs.at(i)->GetData());
    std::cout << "InData" << i << ": ";
    for (size_t i = 0; i < 20; i++) {
      std::cout << inData[i] << " ";
    }
    std::cout << std::endl;
  }
  auto status = session->Run(msInputs);
  if (status != RET_OK) {
    MS_LOGE("Inference error %d", status);
    return status;
  }
  msOutputs = session->GetAllOutput();

  ReadCalibData();
  status = CompareOutput(msOutputs);
  if (cleanData) {
    for (auto &msOutput : msOutputs) {
      for (auto &outputTensor : msOutput.second) {
        delete outputTensor;
      }
    }
    msOutputs.clear();
  }
  return status;
}

STATUS Benchmark::RunBenchmark(DeviceType type) {
  // Load graph
  std::string modelName = _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1);

  MS_LOGI("start reading model file");
  size_t size = 0;
  char *graphBuf = ReadFile(_flags->modelPath.c_str(), &size);
  if (graphBuf == nullptr) {
    MS_LOGE("Load graph failed while running %s", modelName.c_str());
    return RET_ERROR;
  }

  auto startPrepareTime = GetTimeUs();
  ctx = std::make_shared<Context>();
  ctx->deviceCtx.type = type;
  ctx->threadNum = _flags->numThreads;
  ctx->cpuBindMode = static_cast<CpuBindMode>(_flags->cpuBindMode);
  ConfigEnv(*ctx);

  session = CreateSession(graphBuf, size, *ctx);
  if (session == nullptr) {
    MS_LOGE("new session failed while running %s", modelName.c_str());
    return RET_ERROR;
  }
  auto endPrepareTime = GetTimeUs();
#if defined(__arm__)
  MS_LOGI("PrepareTime = %lld ms, ", (endPrepareTime - startPrepareTime) / 1000);
  printf("PrepareTime = %lld ms, ", (endPrepareTime - startPrepareTime) / 1000);
#else
  MS_LOGI("PrepareTime = %ld ms, ", (endPrepareTime - startPrepareTime) / 1000);
  printf("PrepareTime = %ld ms, ", (endPrepareTime - startPrepareTime) / 1000);
#endif

  // Load input
  MS_LOGI("start generate input data");
  auto status = LoadInput();
  if (status != RET_OK) {
    MS_LOGE("Generate input data error");
    return status;
  }
  if (!_flags->resizeDims.empty()) {
    auto startResizeTime = GetTimeUs();
    auto status = session->Resize(msInputs);
    auto endResizeTime = GetTimeUs();
    if (status != RET_OK) {
      MS_LOGE("Resize session failed: %d", status);
      return RET_ERROR;
    } else {
#if defined(__arm__)
      MS_LOGI("ResizeTime = %lld ms, ", (endResizeTime - startResizeTime) / 1000);
#else
      MS_LOGI("ResizeTime = %ld ms, ", (endResizeTime - startResizeTime) / 1000);
#endif
    }
  }

  if (!_flags->calibDataPath.empty()) {
    status = MarkAccuracy();
    if (status != RET_OK) {
      MS_LOGE("Run MarkAccuracy error: %d", status);
      return status;
    }
  } else {
    status = MarkPerformance();
    if (status != RET_OK) {
      MS_LOGE("Run MarkPerformance error: %d", status);
      return status;
    }
  }

  if (cleanData) {
    for (auto &msInput : msInputs) {
      delete msInput;
    }
    msInputs.clear();
    for (auto &data : calibData) {
      data.second->shape.clear();
      data.second->data.clear();
      delete data.second;
    }
    calibData.clear();
  }

  delete graphBuf;
  ctx.reset();
  session.reset();
  return RET_OK;
}

STATUS Benchmark::RunNPUBenchmark() {
  std::string modelName = _flags->modelPath.substr(_flags->modelPath.find_last_of(DELIM_SLASH) + 1);
  // run cpu benchmark to generate baseline data
  cleanData = false;
  RunBenchmark();
  std::vector<Tensor *> baseline;
  for (auto &item : msOutputs) {
    for (auto &tensor : item.second) {
      baseline.push_back(tensor);
    }
  }
  std::cout << "baseline.size " << baseline.size() << std::endl;

  cleanData = true;

  char *omBuf = NULL;
  size_t omBufSize = 0;
  if (_flags->omModelPath.length() > 0) {
    omBuf = ReadFile(_flags->omModelPath.c_str(), &omBufSize);
  }

  ctx->deviceCtx.type = DT_NPU;
  auto npuSession = CreateSession(omBuf, omBufSize, *ctx);

  if (npuSession == nullptr) {
    MS_LOGE("new session failed while running %s", modelName.c_str());
    return RET_ERROR;
  }

  std::cout << "first input:" << ((float *)msInputs[0]->GetData())[0] << std::endl;
  auto status = npuSession->Run(msInputs);
  if (status != RET_OK) {
    MS_LOGE("Inference error %d", status);
    return status;
  }
  auto outputMap = npuSession->GetAllOutput();
  auto outputs = outputMap.begin()->second;

  std::cout << "outputs.size " << outputs.size() << std::endl;

  // compare npu and cpu output
  if (baseline.size() != outputs.size()) {
    MS_LOGE("baseline.size() != outputs.size()");
  } else {
    for (size_t i = 0; i < baseline.size(); i++) {
      Tensor *t1 = baseline[i];
      Tensor *t2 = outputs[i];

      size_t elementSize = t1->GetElementSize();
      if (elementSize != t2->GetElementSize()) {
        MS_LOGE("t1->GetElementSize() != t2->GetElementSize()");
        break;
      }
      std::cout << elementSize << std::endl;

      double bias = 0.0;
      for (size_t s = 0; s < elementSize; s++) {
        auto diff = fabsf(((float *)t1->GetData())[s] - ((float *)t2->GetData())[s]);
        if (diff >= 0.0001) {
          std::cout << "bigger diff at: " << ((float *)t1->GetData())[s] << " vs " << ((float *)t2->GetData())[s]
                    << std::endl;
        }
        bias += diff;
      }
      MS_LOGI("avg bias %f", bias / elementSize);
      std::cout << "avg bias " << bias / elementSize << std::endl;
    }
  }

  for (auto &msOutput : msOutputs) {
    for (auto &outputTensor : msOutput.second) {
      delete outputTensor;
    }
  }
  msOutputs.clear();

  for (auto &msOutput : outputMap) {
    for (auto &outputTensor : msOutput.second) {
      delete outputTensor;
    }
  }
  outputMap.clear();

  for (auto &msInput : msInputs) {
    delete msInput;
  }
  msInputs.clear();
  for (auto &data : calibData) {
    data.second->shape.clear();
    data.second->data.clear();
    delete data.second;
  }
  calibData.clear();

  delete omBuf;
  return RET_OK;
}

STATUS Benchmark::Init() {
  if (this->_flags == nullptr) {
    return RET_ERROR;
  }
  MS_LOGI("ModelPath = %s", this->_flags->modelPath.c_str());
  MS_LOGI("InDataPath = %s", this->_flags->inDataPath.c_str());
  MS_LOGI("InDataType = %s", this->_flags->inDataTypeIn.c_str());
  MS_LOGI("LoopCount = %d", this->_flags->loopCount);
  MS_LOGI("DeviceType = %s", this->_flags->device.c_str());
  MS_LOGI("AccuracyThreshold = %f", this->_flags->accuracyThreshold);
  MS_LOGI("WarmUpLoopCount = %d", this->_flags->warmUpLoopCount);
  MS_LOGI("NumThreads = %d", this->_flags->numThreads);
  MS_LOGI("calibDataPath = %s", this->_flags->calibDataPath.c_str());
  if (this->_flags->cpuBindMode == -1) {
    MS_LOGI("cpuBindMode = MID_CPU");
  } else if (this->_flags->cpuBindMode == 1) {
    MS_LOGI("cpuBindMode = HIGHER_CPU");
  } else {
    MS_LOGI("cpuBindMode = NO_BIND");
  }

  this->_flags->inDataType = this->_flags->inDataTypeIn == "img" ? kImage : kBinary;

  if (_flags->modelPath.empty()) {
    MS_LOGE("modelPath is required");
    return RET_ERROR;
  }
  _flags->InitInputDataList();
  _flags->InitResizeDimsList();
  if (!_flags->resizeDims.empty() && _flags->resizeDims.size() != _flags->input_data_list.size()) {
    MS_LOGE("Size of input resizeDims should be equal to size of input inDataPath");
    return RET_ERROR;
  }

  return RET_OK;
}

int RunBenchmark(int argc, const char **argv) {
  BenchmarkFlags flags;
  Option<std::string> err = flags.ParseFlags(argc, argv);

  if (err.IsSome()) {
    std::cerr << err.Get() << std::endl;
    std::cerr << flags.Usage() << std::endl;
    return -1;
  }

  if (flags.help) {
    std::cerr << flags.Usage() << std::endl;
    return 0;
  }

  Benchmark mBenchmark(&flags);
  auto status = mBenchmark.Init();
  if (status != RET_OK) {
    MS_LOGE("Benchmark init Error : %d", status);
    return 1;
  }

  if (flags.device == "NPU") {
    status = mBenchmark.RunBenchmark(DT_NPU);
  } else {
    status = mBenchmark.RunBenchmark();
  }

  if (status != RET_OK) {
    MS_LOGE("Run Benchmark Error : %d", status);
    return 1;
  }

  MS_LOGI("end of benchmark");
  return 0;
}
}  // namespace minnie
}  // namespace mindspore
