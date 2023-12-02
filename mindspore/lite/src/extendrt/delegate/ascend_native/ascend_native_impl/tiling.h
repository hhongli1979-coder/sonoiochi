/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
 * This file contains code of cpu debug and npu code.We read data from bin file
 * and write result to file.
 */
#ifndef TILING_H_
#define TILING_H_
#include <iostream>
#include <vector>
namespace mindspore::ascend_native {
int buildTiling(int blockDim, int M, int N, int K, bool transposeA, bool transposeB, bool isBias, void *tilingPtr);
int tilingSize();
}  // namespace mindspore::ascend_native
#endif  // TILING_H_
