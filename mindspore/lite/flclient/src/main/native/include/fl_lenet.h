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
#include <stdbool.h>
#include <stdio.h>
#include "microtensor.h"
#include "train_parameters.h"

#ifdef __cplusplus
extern "C" {
#endif

struct TrainParameter {
  float beta1_;
  float beta2_;
  float epsilon_;
};

enum EarlyStopType {
  Diff = 0,
  WeigthDiff = 1,
  Abs = 2,
};

struct EarlyStop {
  enum EarlyStopType type;
  float tolerate;
};

// set input tensors
int fl_lenet_SetInputs(const void **inputs, int num);

// get output tensors
const MicroTensorList *fl_lenet_GetOutputs();

void fl_lenet_Init(void *weightBuffer, int weightSize);

unsigned int fl_lenet_GetBufferSize();

void fl_lenet_SetBuffer(void *buffer);

/**
 * interface for do inference, inputs and buffers should be set.
 * */
void fl_lenet_Predict();

unsigned int fl_lenet_GetFeatureBufferSize();

FeatureParam *fl_lenet_GetFeatures(int *size);

/**
 * Train Function
 * @param epoch, the train epoch
 * @param iterations, the train data(contains lable, for example <predict_data, lable data>)'s count
 * @param input_data, the address for train data
 * @param use_train_param, default parameters already exists, such as the momentum, user can update these
 * parameters to improve the accuracy
 * @param paramter, the TrainParameter contains epsilon/beta1/beta2
 * @return status
 */
int fl_lenet_Train(const int epoch, const int iterations, bool use_train_param, const struct TrainParameter *parameter,
                   const struct EarlyStop *early_stop);

int fl_lenet_UpdateFeatures(FeatureParam *features, int size);

#ifdef __cplusplus
}
#endif
