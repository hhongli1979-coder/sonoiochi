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

#ifndef MSLITE_FL_UTIL_H
#define MSLITE_FL_UTIL_H

#include <string>
#include "include/train/train_session.h"

using mindspore::session::TrainFeatureParam;
using mindspore::session::TrainSession;
using mindspore::tensor::MSTensor;
int GetFeatures(TrainSession *train_session, TrainFeatureParam ***features,
                              int *size);
int UpdateFeatures(TrainSession *train_session,const std::string &update_ms_file, TrainFeatureParam *new_features, int size);
TrainSession *CreateSession(const std::string &ms_file);
TrainSession *CreateSession(char* model_buffer,size_t buffen_len);
MSTensor *SearchOutputsForSize(TrainSession *train_session, size_t size);
float GetLoss(TrainSession *train_session);
std::vector<int> GetInferResult(TrainSession *session,int num_of_class);
float CalculateAccuracy(TrainSession *session,const std::vector<int> &labels,int num_of_class);
#endif  // MSLITE_FL_UTIL_H
