/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
 * This file contains code of cpu debug and npu code.We read data from bin file
 * and write result to file.
 */
#define __gm__
#include "tiling_if.h"
#include "tiling.h"
#include <stdio.h>
#include <sstream>
namespace mindspore::ascend_native {
void buildMMExtra(mindspore::ascend_native::MMExtra *e, uint32_t bmm_num, uint32_t lda, uint32_t ldb, uint32_t ldc) {
  e->bmm_num_ = bmm_num;
  e->lda_ = lda;
  e->ldb_ = ldb;
  e->ldc_ = ldc;
}

int buildTiling(int blockDim, int M, int N, int K, bool transposeA, bool transposeB, bool isBias, void *tilingPtr,
                int size) {
  return buildTiling(blockDim, M, N, K, transposeA, transposeB, isBias, tilingPtr);
}

int tiling_size() { return tilingSize(); }
}  // namespace mindspore::ascend_native
