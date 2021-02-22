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

#include "Adapter/train_loop.h"
#include <sys/stat.h>
#include <vector>
#include <memory>
#include <algorithm>
#include "Core/Common.h"
#include "include/errorcode.h"
#include "include/train/train_loop_callback.h"

using mindspore::session::RET_CONTINUE;
using mindspore::session::RET_EXIT;
using mindspore::session::RET_STOP_TRAINING;
using mindspore::session::TrainLoopCallBackData;


TrainLoopAppAdapter::~TrainLoopAppAdapter() {
    if (train_session_ != nullptr) delete train_session_;
}

int TrainLoopAppAdapter::TrainApp(int epochs, MindDataAdapter *ds, std::vector<TrainLoopCallBack *> cbs, LoadAppDataFunc load_func) {
  train_session_->Train();
  TrainLoopCallBackData cb_data(true, epoch_, train_session_, this);

  if (load_func == nullptr) load_func = TrainLoopAppAdapter::LoadData;

  for (auto cb : cbs) cb->Begin(cb_data);

  for (int i = 0; i < epochs; i++) {
    cb_data.epoch_ = epoch_++;
    for (auto cb : cbs) cb->EpochBegin(cb_data);

    ds->RestartIter();
    MDRow row;
    struct timespec c_start1 {};
    int success = ds->GetNext(row);
    int s = 0;

    while (success >= 0 && !g_preemptiveModeFlag) {
      if (CheckMDErrors(success, &row)) {
        success = ds->GetNext(row);
        continue;
      }

      auto ret = load_func(cb_data.session_->GetInputs(), &row);
      if (ret != RET_OK) break;

      cb_data.step_ = s++;
      for (auto cb : cbs) cb->StepBegin(cb_data);

      train_session_->RunGraph(before_cb_, after_cb_);
      for (auto cb : cbs) cb->StepEnd(cb_data);
      success = ds->GetNext(row);
    }

    int break_loop = false;
    for (auto cb : cbs) {
      int ret = cb->EpochEnd(cb_data);
      if (ret != RET_CONTINUE) {
        if (ret == RET_EXIT) {
          __android_log_print(ANDROID_LOG_ERROR, TAG, "TError in TrainLoopAppAdapter callback");
          return RET_ERROR;
        }
        if (ret == RET_STOP_TRAINING) {
          break_loop = true;
        }
      }
    }
    if (break_loop) {
      break;
    }
  }

  for (auto cb : cbs) cb->End(cb_data);
  return RET_OK;
}

int TrainLoopAppAdapter::EvalApp(MindDataAdapter  *ds, std::vector<TrainLoopCallBack *> cbs, int max_steps,
                              LoadAppDataFunc load_func) {
  train_session_->Eval();
  TrainLoopCallBackData cb_data(false, epoch_, train_session_, this);

  if (load_func == nullptr) load_func = TrainLoopAppAdapter::LoadData;

  for (auto metric : metrics_) metric->Clear();
  for (auto cb : cbs) cb->Begin(cb_data);
  for (auto cb : cbs) cb->EpochBegin(cb_data);

  MDRow row;
  struct timespec c_start1 {};
  int success = ds->GetNext(row);
  int s = 0;

  while (success >= 0 && !g_preemptiveModeFlag) {
    if (CheckMDErrors(success, &row)) {
      success = ds->GetNext(row);
      continue;
    }

    if (s >= max_steps) break;
    auto ret = load_func(cb_data.session_->GetInputs(), &row);
    if (ret != RET_OK) break;

    cb_data.step_ = ++s;
    for (auto cb : cbs) cb->StepBegin(cb_data);

    train_session_->RunGraph(before_cb_, after_cb_);
    for (auto cb : cbs) cb->StepEnd(cb_data);

    auto outputs = cb_data.session_->GetPredictions();
    for (auto metric : metrics_) metric->Update(cb_data.session_->GetInputs(), outputs);
    ds->GetNext(row);
  }
  for (auto cb : cbs) cb->EpochEnd(cb_data);
  for (auto cb : cbs) cb->End(cb_data);

  return RET_OK;
}

bool TrainLoopAppAdapter::CheckMDErrors(int success, MDRow* row) {
    bool status = false;
    if (success == 1) {
        __android_log_print(ANDROID_LOG_INFO, TAG,"Attention: success == 1");
        status = true;
    }

    if (row->image.Size() == 0) {
        __android_log_print(ANDROID_LOG_INFO, TAG, "Attention: image.size == 0");
        status = true;
    }
    return status;
}

int TrainLoopAppAdapter::LoadData(std::vector<MSTensor *> inputs, MDRow *row_vec) {
  auto num_of_inputs = inputs.size();
  if ((num_of_inputs == 0) || (row_vec == nullptr)) {
    return RET_STOP_TRAINING;
  }
#if 0
  for (unsigned int i = 0; i < num_of_inputs; i++) {
    unsigned char *input_data = reinterpret_cast<unsigned char *>(inputs.at(i)->MutableData());
    const unsigned char *row_data = reinterpret_cast<const unsigned char *>(row_vec->at(i).MutableData());
    auto data_size = row_vec->at(i).DataSize();
    if (data_size != inputs.at(i)->Size()) {
      MS_LOG(WARNING) << "Model Input tensor " << i << " size (" << inputs.at(i)->Size()
                      << ") does not match dataset size (" << data_size << ")\n";
      return RET_STOP_TRAINING;
    }
    std::copy(row_data, row_data + data_size, input_data);
  }
#endif
  return RET_OK;
}

int TrainLoopAppAdapter::LoadPartialData(std::vector<MSTensor *> inputs, MDRow *row_vec) {
  auto num_of_inputs = inputs.size();
  if ((num_of_inputs == 0) || (row_vec == nullptr)) {
    return RET_STOP_TRAINING;
  }
#if 0
  for (unsigned int i = 0; i < row_vec->size(); i++) {
    unsigned char *input_data = reinterpret_cast<unsigned char *>(inputs.at(i)->MutableData());
    const unsigned char *row_data = reinterpret_cast<const unsigned char *>(row_vec->at(i).MutableData());
    auto data_size = row_vec->at(i).DataSize();
    if (data_size != inputs.at(i)->Size()) {
      MS_LOG(WARNING) << "Model Input tensor " << i << " size (" << inputs.at(i)->Size()
                      << ") does not match dataset size (" << data_size << ")\n";
      return RET_STOP_TRAINING;
    }
    std::copy(row_data, row_data + data_size, input_data);
  }
#endif
  return RET_OK;
}



