/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
 * This file contains code of cpu debug and npu code.We read data from bin file
 * and write result to file.
 */
#pragma once
#include <vector>
#include "extendrt/delegate/ascend_native/ascend_native_impl/utils.h"
namespace mindspore::ascend_native {
int buildTiling(int blockDim, int M, int N, int K, bool transposeA, bool transposeB, bool isBias, void *tilingPtr,
                int size);
int tiling_size();
void buildMMExtra(mindspore::ascend_native::MMExtra *e, uint32_t bmm_num = 1, uint32_t lda = -1, uint32_t ldb = -1,
                  uint32_t ldc = -1);
}  // namespace mindspore::ascend_native
