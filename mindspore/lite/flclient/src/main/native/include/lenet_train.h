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

#ifndef MSLITE_FL_LITE_LENET_H
#define MSLITE_FL_LITE_LENET_H

#include <string>
#include "include/train_session.h"

using mindspore::session::TrainFeatureParam;

int fl_lenet_lite_Train(const std::string &ms_file, const int batch_num, const int iterations);

float fl_lenet_lite_Inference(const std::string &ms_file, int batch_num, int test_nums);

int fl_lenet_lite_GetFeatures(const std::string &update_ms_file, mindspore::session::TrainFeatureParam ***features,
                              int *size);
int fl_lenet_lite_UpdateFeatures(const std::string &update_ms_file, TrainFeatureParam *new_features, int size);
mindspore::session::TrainSession *GetSession(const std::string &ms_file, bool train_mode = false);

int fl_lenet_lite_SetInputs(const std::string &files, int num);
#endif  // MSLITE_FL_LITE_LENET_H
