/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_BRISQUE_C_H
#define TOD_ALGORITHMS_BRISQUE_C_H

#include "../../libsvm/svm.h"

#ifdef __cplusplus
extern "C" {
#endif

const float CHANNEL_R_WEIGHT = 0.299;
const float CHANNEL_G_WEIGHT = 0.587;
const float CHANNEL_B_WEIGHT = 0.114;

float BrisqueFrgb(const float* hwcRgb, int h, int w, const struct svm_model* model);

#ifdef __cplusplus
}
#endif

#endif  // TOD_ALGORITHMS_BRISQUE_C_H
