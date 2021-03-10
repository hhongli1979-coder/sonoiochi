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
#ifndef MINDSPORE_LITE_MICRO_COMPUTE_GRADIENT_H_
#define MINDSPORE_LITE_MICRO_COMPUTE_GRADIENT_H_

#include "nnacl/op_base.h"
#include "train_parameters.h"

int SaveFeaturesToBuffer(FeatureParam *feature_params, int n, void *buffer);

/**
 * 1. load feature map date from net file
 * 2. calculate gradient
 * 3. rewrite the gradient in the origin params_buffer
 * @param feature_params
 * @param params_buffer
 * @param n, feature_params nums
 * @return
 */
int ComputeTrainGradient(FeatureParam *feature_params, int n, void *buffer);

#endif  // MINDSPORE_LITE_MICRO_COMPUTE_GRADIENT_H_
