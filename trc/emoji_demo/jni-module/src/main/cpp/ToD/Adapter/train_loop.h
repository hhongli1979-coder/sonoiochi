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
#ifndef TOD_ADAPTER_TRAIN_LOOP_H_
#define TOD_ADAPTER_TRAIN_LOOP_H_
#include <vector>
#include <string>
#include <tuple>
#include <memory>
#include <unordered_map>
#include "include/ms_tensor.h"
#include "include/train/train_loop.h"
#include "include/train/metrics.h"
#include "include/train_session.h"
#include "include/errorcode.h"
#include "MD/MindDataAdapter.h"
#include <Adapter/train_loop.h>

using mindspore::KernelCallBack;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::session::TrainLoopCallBack;
using mindspore::session::TrainSession;
using mindspore::tensor::MSTensor;
using LoadAppDataFunc = std::function<int(std::vector<MSTensor *> inputs, MDRow *dataset_row)>;

class TrainLoopAppAdapter : public mindspore::session::TrainLoop {
 public:
  explicit TrainLoopAppAdapter(TrainSession *session) : train_session_(session) {}

  TrainSession *train_session() override { return train_session_; }

  int Reset() override {
    epoch_ = 0;
    return RET_OK;
  }

  virtual ~TrainLoopAppAdapter();

  int Init(std::vector<mindspore::session::Metrics *> metrics) override {
    metrics_ = metrics;
    return RET_OK;
  }

  int SetKernelCallBack(const KernelCallBack &before, const KernelCallBack &after) override {
    before_cb_ = before;
    after_cb_ = after;
    return RET_OK;
  }

  int Train(int epochs, mindspore::dataset::Dataset *dataset, std::vector<TrainLoopCallBack *> cbs,
            mindspore::LoadDataFunc load_func) override {
    return RET_ERROR;
  }

  int Eval(mindspore::dataset::Dataset *dataset, std::vector<TrainLoopCallBack *> cbs,
           mindspore::LoadDataFunc load_func, int max_steps) override {
    return RET_ERROR;
  }

  int TrainApp(int epochs, MindDataAdapter *dataset, std::vector<TrainLoopCallBack *> cbs,
               LoadAppDataFunc load_func = nullptr);
  int EvalApp(MindDataAdapter *dataset, std::vector<TrainLoopCallBack *> cbs, int max_steps = 0,
              LoadAppDataFunc load_func = nullptr);

  std::vector<mindspore::session::Metrics *> GetMetrics() override { return metrics_; }

 protected:
  static int LoadData(std::vector<MSTensor *> inputs, MDRow *dataset_row);
  static int LoadPartialData(std::vector<MSTensor *> inputs, MDRow *dataset_row);
  bool CheckMDErrors(int success, MDRow *row);

  TrainSession *train_session_ = nullptr;
  unsigned int epoch_ = 0;
  KernelCallBack before_cb_ = nullptr;
  KernelCallBack after_cb_ = nullptr;
  int batch_size;
  std::vector<mindspore::session::Metrics *> metrics_;
};
#endif  // TOD_ADAPTER_TRAIN_LOOP_H_
