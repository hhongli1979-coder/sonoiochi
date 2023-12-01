/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2023. All rights reserved.
 * This file contains code of cpu debug and npu code.We read data from bin file
 * and write result to file.
 */

#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <string>
#include <iostream>
#include "tiling_api.h"
#include "extendrt/delegate/ascend_native/ascend_native_impl/utils.h"
using  matmul_tiling::TPosition;
using  matmul_tiling::CubeFormat;
using  matmul_tiling::DataType;
using  matmul_tiling::MatmulApiTiling;
using  matmul_tiling::MultiCoreMatmulTiling;


namespace mindspore::ascend_native {
int buildTiling(int blockDim, int M, int N, int K, bool transposeA, bool transposeB, bool isBias, void *tilingPtr) {
  optiling::TCubeTiling tilingData;
  TPosition leftPos = TPosition::GM;
  CubeFormat leftFormat = CubeFormat::ND;
  DataType leftDtype = DataType::DT_FLOAT16;

  TPosition rightPos = TPosition::GM;
  CubeFormat rightFormat = CubeFormat::ND;
  DataType rightDtype = DataType::DT_FLOAT16;

  TPosition resPos = TPosition::GM;
  CubeFormat resFormat = CubeFormat::ND;
  DataType resDtype = DataType::DT_FLOAT16;

  TPosition biasPos = TPosition::GM;
  CubeFormat biasFormat = CubeFormat::ND;
  DataType biasDtype = DataType::DT_FLOAT16;

  tilingData.set_usedCoreNum(blockDim);
  if (blockDim == 1) {
    MatmulApiTiling tilingApi;
    tilingApi.SetAType(leftPos, leftFormat, leftDtype, transposeA);
    tilingApi.SetBType(rightPos, rightFormat, rightDtype, static_cast<bool>(transposeB));
    tilingApi.SetCType(resPos, resFormat, resDtype);
    tilingApi.SetBiasType(biasPos, biasFormat, biasDtype);
    tilingApi.SetShape(M, N, K);
    tilingApi.SetOrgShape(M, N, K);
    tilingApi.SetBias(isBias);
    tilingApi.SetBufferSpace(-1, -1, -1);
    tilingApi.SetDoubleBuffer(true, true, true, true);
    int64_t res = tilingApi.GetTiling(tilingData);
    if (res == -1) {
      TILING_LOG_ERROR(% s, "gen tiling failed");
      return res;
    }
  } else {
    MultiCoreMatmulTiling tilingApi;
    tilingApi.SetDim(blockDim);
    tilingApi.SetAType(leftPos, leftFormat, leftDtype, transposeA);
    tilingApi.SetBType(rightPos, rightFormat, rightDtype, transposeB);
    tilingApi.SetCType(resPos, resFormat, resDtype);
    tilingApi.SetBiasType(biasPos, biasFormat, biasDtype);
    tilingApi.SetShape(M, N, K);
    tilingApi.SetOrgShape(M, N, K);

    tilingApi.SetBias(static_cast<bool>(isBias));
    tilingApi.SetBufferSpace(-1, -1, -1);
    tilingApi.SetDoubleBuffer(true, true, true, true);
    int64_t res = tilingApi.GetTiling(tilingData);
    if (res == -1) {
      TILING_LOG_ERROR(% s, "gen tiling failed");
      return res;
    }
  }
  tilingData.SaveToBuffer(tilingPtr, tilingData.GetDataSize());
  return 0;
}

int tilingSize() {
  optiling::TCubeTiling tiling_data;
  return tiling_data.GetDataSize();
}

}  // namespace mindspore::ascend_native
