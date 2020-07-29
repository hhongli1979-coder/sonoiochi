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

#include "tools/time_profile/time_profile.h"
#define __STDC_FORMAT_MACROS
#include <cinttypes>
#undef __STDC_FORMAT_MACROS
#include <cmath>
#include <algorithm>
#include <utility>
#include "include/ms_tensor.h"
#include "utils/log_adapter.h"
#include "include/context.h"

namespace mindspore {
namespace lite {
int TimeProfile::GenerateRandomData(size_t size, void *data) {
  MS_ASSERT(data != nullptr);
  char *castedData = static_cast<char *>(data);
  for (size_t i = 0; i < size; i++) {
    castedData[i] = static_cast<char>(i);
  }
  return RET_OK;
}

int TimeProfile::GenerateInputData() {
  for (auto tensor : msInputs) {
    MS_ASSERT(tensor != nullptr);
    auto inputData = tensor->MutableData();
    if (inputData == nullptr) {
      MS_LOG(ERROR) << "MallocData for inTensor failed";
    }
    MS_ASSERT(tensor->GetData() != nullptr);
    auto tensorByteSize = tensor->Size();
    auto status = GenerateRandomData(tensorByteSize, inputData);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Generate RandomData for inTensor failed %d" << status;
    }
  }
  return RET_OK;
}

int TimeProfile::ReadInputFile() {
  if (msInputs.empty()) {
    return RET_OK;
  }

  auto inTensor = msInputs.at(0);
  MS_ASSERT(inTensor != nullptr);

  size_t size;
  char *binBuf = ReadFile(_flags->inDataPath.c_str(), &size);

  auto tensorDataSize = inTensor->Size();
  if (size != tensorDataSize) {
    MS_LOG(ERROR) << "Input binary file size error, required: %zu, in fact: %zu" << tensorDataSize << size;
  }
  auto inputData = inTensor->MutableData();
  memcpy(inputData, binBuf, tensorDataSize);
  return RET_OK;
}

int TimeProfile::LoadInput() {
  if (_flags->inDataPath.empty()) {
    auto status = GenerateInputData();
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Generate input data error " << status;
    }
  } else {
    auto status = ReadInputFile();
    if (status != RET_OK) {
      MS_LOG(ERROR) << "ReadInputFile error, " << status;
    }
  }
  return RET_OK;
}

int TimeProfile::InitSession() {
  size_t size = 0;
  char *graphBuf = ReadFile(_flags->modelPath.c_str(), &size);
  if (graphBuf == nullptr) {
    MS_LOG(ERROR) << "Load graph failed, path %s" << _flags->modelPath;
  }

  auto ctx = new lite::Context;
  ctx->cpuBindMode = static_cast<CpuBindMode>(_flags->cpuBindMode);
  ctx->deviceCtx.type = lite::DT_CPU;
  ctx->threadNum = _flags->numThreads;

  sess = session::LiteSession::CreateSession(ctx);
  if (sess == nullptr) {
    MS_LOG(ERROR) << "New session failed while running.";
  }

  return RET_OK;
}

int TimeProfile::InitCallbackParameter() {
  // before callback
  mBeforeCallBack = [&] (std::vector<tensor::LiteTensor *> *beforeInputs,
                        std::vector<tensor::LiteTensor *> *beforeOutputs,
                        const session::CallBackParam &callParam) {
    if (beforeInputs != nullptr) {
      MS_LOG(INFO) << "The num of beforeInputs is %zu: " << beforeInputs->size();
    }
    if (beforeOutputs != nullptr) {
      MS_LOG(INFO) << "The num of beforeOutputs is %zu: " << beforeOutputs->size();
    }
    if (opTimesByType.find(callParam.nodeType) == opTimesByType.end()) {
      opTimesByType.insert(std::make_pair(callParam.nodeType, std::make_pair(0, 0.0f)));
    }
    if (opTimesByName.find(callParam.nodeName) == opTimesByName.end()) {
      opTimesByName.insert(std::make_pair(callParam.nodeName, std::make_pair(0, 0.0f)));
    }

    nOpCallTimesTotal++;
    opBegin = GetTimeUs();
    return true;
  };

  // after callback
  mAfterCallBack = [&](std::vector<tensor::LiteTensor *> *afterInputs,
                       std::vector<tensor::LiteTensor *> *afterOutputs,
                         const session::CallBackParam &callParam) {
    uint64_t opEnd = GetTimeUs();

    if (afterInputs != nullptr) {
      MS_LOG(INFO) << "The num of beforeInputs is %zu: " << afterInputs->size();
    }
    if (afterOutputs != nullptr) {
      MS_LOG(INFO) << "The num of beforeOutputs is %zu: " << afterOutputs->size();
    }

    float cost = static_cast<float>(opEnd - opBegin) / 1000.0f;
    fOpCostTotal += cost;
    opTimesByType[callParam.nodeType].first++;
    opTimesByType[callParam.nodeType].second += cost;
    opTimesByName[callParam.nodeName].first++;
    opTimesByName[callParam.nodeName].second += cost;
    return true;
  };

  return RET_OK;
}

int TimeProfile::Init() {
  if (this->_flags == nullptr) {
    return 1;
  }
  MS_LOG(INFO) << "ModelPath = " << _flags->modelPath;
  MS_LOG(INFO) << "InDataPath = " << _flags->inDataPath;
  MS_LOG(INFO) << "LoopCount = " << _flags->loopCount;
  MS_LOG(INFO) << "NumThreads = " << _flags->numThreads;
  if (_flags->cpuBindMode == -1) {
    MS_LOG(INFO) << "cpuBindMode = MID_CPU";
  } else if (_flags->cpuBindMode == 1) {
    MS_LOG(INFO) << "cpuBindMode = HIGHER_CPU";
  } else {
    MS_LOG(INFO) << "cpuBindMode = NO_BIND";
  }

  if (_flags->modelPath.empty()) {
    MS_LOG(ERROR) << "modelPath is required";
    return 1;
  }

  auto status = InitSession();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Init session failed.";
  }

  status = this->LoadInput();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Load input failed.";
  }

  status = InitCallbackParameter();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Init callback Parameter failed.";
  }

  return RET_OK;
}

int TimeProfile::PrintResult(const std::vector<std::string>& title,
                             const std::map<std::string, std::pair<int, float>>& result) {
  std::vector<size_t> columnLenMax(5);
  std::vector<std::vector<std::string>> rows;

  for (auto &iter : result) {
    char stringBuf[5][100] = {};
    std::vector<std::string> columns;
    int len;

    len = iter.first.size();
    if (len > columnLenMax.at(0)) {
      columnLenMax.at(0) = len + 4;
    }
    columns.push_back(iter.first);

    len = sprintf_s(stringBuf[1], 100, "%f", iter.second.second / _flags->loopCount);
    if (len > columnLenMax.at(1)) {
      columnLenMax.at(1) = len + 4;
    }
    columns.push_back(std::string(stringBuf[1]));

    len = sprintf_s(stringBuf[2], 100, "%f", iter.second.second/fOpCostTotal);
    if (len > columnLenMax.at(2)) {
      columnLenMax.at(2) = len + 4;
    }
    columns.push_back(std::string(stringBuf[2]));

    len = sprintf_s(stringBuf[3], 100, "%d", iter.second.first);
    if (len > columnLenMax.at(3)) {
      columnLenMax.at(3) = len + 4;
    }
    columns.push_back(std::string(stringBuf[3]));

    len = sprintf_s(stringBuf[4], 100, "%f", iter.second.second);
    if (len > columnLenMax.at(4)) {
      columnLenMax.at(4) = len + 4;
    }
    columns.push_back(std::string(stringBuf[4]));

    rows.push_back(columns);
  }

  printf("-------------------------------------------------------------------------\n");
  for (int i = 0; i < 5 ; i++) {
    auto printBuf = title[i];
    if (printBuf.size() > columnLenMax.at(i)) {
      columnLenMax.at(i) = printBuf.size();
    }
    printBuf.resize(columnLenMax.at(i), ' ');
    printf("\e[7m" "%s\t" "\e[0m", printBuf.c_str());
  }
  printf("\n");
  for (int i = 0; i < rows.size(); i++) {
    for (int j = 0; j < 5; j++) {
      auto printBuf = rows[i][j];
      printBuf.resize(columnLenMax.at(i), ' ');
      printf("%s\t", printBuf.c_str());
    }
    printf("\n");
  }
  return RET_OK;
}

int TimeProfile::RunTimeProfile() {
  uint64_t timeAvg = 0;

  // Load graph
  std::string modelName = _flags->modelPath.substr(_flags->modelPath.find_last_of("/") + 1);

  MS_LOG(INFO) << "start reading model file";
  size_t size = 0;
  char *graphBuf = ReadFile(_flags->modelPath.c_str(), &size);
  if (graphBuf == nullptr) {
    MS_LOG(ERROR) << "Load graph failed while running %s", modelName.c_str();
    return 1;
  }
  auto model = lite::Model::Import(graphBuf, size);

  auto ret = sess->CompileGraph(model.get());
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Compile graph failed.";
  }

  // load input  todo (liuyu): is it necessary?
  MS_LOG(INFO) << "start generate input data";
  auto status = LoadInput();
  if (status != 0) {
    MS_LOG(ERROR) << "Generate input data error";
    return status;
  }

  // run graph and test
  for (int i = 0; i < _flags->loopCount; i++) {
    sess->BindThread(true);
    uint64_t runBegin = GetTimeUs();

    ret = sess->RunGraph();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Run graph failed.";
    }
    auto outputs = sess->GetOutputs();  // todo (liuyu): is it necessary?

    uint64_t  runEnd = GetTimeUs();
    uint64_t time = runEnd - runBegin;
    timeAvg += time;
    sess-> BindThread(false);
    /*
    for(auto &output : outputs) {
      for (auto &outputTensor : output.second) {
        delete outputTensor;
      }
    }*/
    outputs.clear();
  }

  timeAvg /= _flags->loopCount;
  float runCost = static_cast<float>(timeAvg) / 1000.0f;

  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Run session failed.";
  }

  const std::vector<std::string> perOpName = {"opName", "avg(ms)", "percent", "calledTimes", "opTotalTime"};
  const std::vector<std::string> perOpType = {"opType", "avg(ms)", "percent", "calledTimes", "opTotalTime"};
  PrintResult(perOpName, opTimesByName);
  PrintResult(perOpType, opTimesByType);

  printf("\n total time:     %5.5f ms,   kernel cost:   %5.5f ms \n\n", runCost, fOpCostTotal / _flags->loopCount);
  printf("-------------------------------------------------------------------------\n");

  for (auto &msInput : msInputs) {
    delete msInput;
  }
  msInputs.clear();
  delete graphBuf;
  return ret;
}

int RunTimeProfile(int argc, const char **argv) {
  TimeProfileFlags flags;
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

  TimeProfile mTimeProfile(&flags);
  auto ret = mTimeProfile.Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init TimeProfile failed.";
  }

  ret = mTimeProfile.RunTimeProfile();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Run TimeProfile failed.";
  }

  return RET_OK;
}

}  // namespace lite
}  // namespace mindspore
