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
#include "src/nnie_cfg_parser.h"
#include <climits>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "include/errorcode.h"
#include "src/nnie_manager.h"
#include "src/nnie_print.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
namespace mindspore {
namespace nnie {
namespace {
constexpr auto kTimeStep = "TimeStep";
constexpr auto kMazRoiNum = "MaxROINum";
constexpr auto kCoreIds = "CoreIds";
constexpr auto DELIM = ",";
constexpr int MAX_CORE_ID = 7;
}  // namespace
bool IsValidUnsignedNum(const std::string &num_str) {
  return !num_str.empty() && std::all_of(num_str.begin(), num_str.end(), ::isdigit);
}
void Flags::Init(const kernel::Kernel &kernel) {
  auto nnie_arg = kernel.GetConfig("nnie");
  if (nnie_arg.find(kTimeStep) != dpico_arg.end()) {
    if (IsValidUnsignedNum(dpico_arg.at(kTimeStep)) == true) {
      this->time_step_ = stoi(dpico_arg.at(kTimeStep));
    } else {
      LOGE("TIME_STEP ENV is invalid, now set to default value %d", this->time_step_);
    }
  } else {
    LOGW("TIME_STEP ENV is not set, now set to default value %d", this->time_step_);
  }

  if (nnie_arg.find(kMazRoiNum) != dpico_arg.end()) {
    if (IsValidUnsignedNum(dpico_arg.at(kMazRoiNum)) == true) {
      this->max_roi_num_ = stoi(dpico_arg.at(kMazRoiNum));
    } else {
      LOGE("MAX_ROI_NUM ENV is invalid, now set to default value %d", this->max_roi_num_);
    }
  } else {
    LOGW("MAX_ROI_NUM ENV is not set, now set to default value %d", this->max_roi_num_);
  }

  if (nnie_arg.find(kCoreIds) != dpico_arg.end()) {
    auto ids = dpico_arg.at(kCoreIds);
      auto iter = std::find_if(ids, ids + strlen(ids), [](char val) { return (val < '0' || val > '9') && val != ','; });
      std::vector<int> core_ids;
      if (iter != ids) {
        *iter = '\0';
        char *saveptr;
        char *p = strtok_r(ids, DELIM, &saveptr);
        while (p != nullptr) {
          int id = atoi(p);
          p = strtok_r(NULL, DELIM, &saveptr);
          if (id > MAX_CORE_ID || id < 0) {
            LOGE("id is out of range");
            continue;
          }
          if (std::find(core_ids.begin(), core_ids.end(), id) != core_ids.end()) {
            continue;
          }
          core_ids.push_back(id);
        }
      }
      if (!core_ids.empty()) {
        this->core_ids_ = core_ids;
      } else {
        std::string message =
          "CORE_IDS ENV is invalid, now set to default value {" + std::to_string(this->core_ids_.front()) + "}";
        LOGE(message.c_str());
      }
  } else {
    std::string message =
      "CORE_IDS ENV is not set, now set to default value {" + std::to_string(this->core_ids_.front()) + "}";
    LOGW(message.c_str());
  }
}
}  // namespace nnie
}  // namespace mindspore
