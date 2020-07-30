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
#ifndef MINNIE_TIMEPROFILE_TIMEPROFILE_H_
#define MINNIE_TIMEPROFILE_TIMEPROFILE_H_

#include <getopt.h>
#include <signal.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <utility>

#include "tools/common/flag_parser.h"
#include "src/common/file_utils.h"
#include "src/common/utils.h"
#include "schema/model_generated.h"
#include "include/model.h"
#include "include/lite_session.h"
#include "include/inference.h"


namespace mindspore {
namespace lite {

class MS_API TimeProfileFlags : public virtual FlagParser {
 public:
  TimeProfileFlags() {
    AddFlag(&TimeProfileFlags::modelPath, "modelPath", "Input model path", "");
    AddFlag(&TimeProfileFlags::inDataPath, "inDataPath", "Input data path, if not set, use random input", "");
    AddFlag(&TimeProfileFlags::cpuBindMode, "cpuBindMode",
            "Input -1 for MID_CPU, 1 for HIGHER_CPU, 0 for NO_BIND, defalut value: 1", 1);
    AddFlag(&TimeProfileFlags::loopCount, "loopCount", "Run loop count", 10);
    AddFlag(&TimeProfileFlags::numThreads, "numThreads", "Run threads number", 2);
  }

  ~TimeProfileFlags() override = default;

 public:
  std::string modelPath;
  std::string inDataPath;
  int cpuBindMode = 1;
  int loopCount;
  int numThreads;
};

class MS_API TimeProfile {
 public:
  explicit TimeProfile(TimeProfileFlags *flags) : _flags(flags) {}
  ~TimeProfile() = default;

  int Init();
  int RunTimeProfile();

 private:
  int GenerateRandomData(size_t size, void *data);
  int GenerateInputData();
  int LoadInput();
  int ReadInputFile();
  int InitCallbackParameter();
  int InitSession();
  int PrintResult(const std::vector<std::string>& title, const std::map<std::string, std::pair<int, float>>& result);

 private:
  TimeProfileFlags *_flags;
  std::vector<mindspore::tensor::MSTensor *> msInputs;
  session::LiteSession *sess;

  // callback parameters
  uint64_t opBegin = 0;
  int nOpCallTimesTotal = 0;
  float fOpCostTotal = 0.0f;
  std::map<std::string, std::pair<int, float>> opTimesByType;
  std::map<std::string, std::pair<int, float>> opTimesByName;

  session::KernelCallBack mBeforeCallBack;
  session::KernelCallBack mAfterCallBack;
};

int MS_API RunTimeProfile(int argc, const char **argv);
}  // namespace lite
}  // namespace mindspore
#endif  // MINNIE_TIMEPROFILE_TIMEPROFILE_H_
