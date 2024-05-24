/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "correlate.h"
#include <cstdint>
#include <string.h>
#include "Eigen/Dense"
#include "context/inc/cpu_kernel_utils.h"
#include "securec.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char *kCorrelate = "Correlate";
using complex64 = std::complex<float>;
using complex128 = std::complex<double>;
using float16 = Eigen::half;
}  // namespace

namespace aicpu {
template <typename T>
void CorrelateCpuKernel::CorrelatePad(T *source_array, T *padded_array, int64_t padded_array_size, int64_t long_size,
                                      int64_t short_size, std::string mode) {
  for (int64_t i = 0; i < padded_array_size; i++) {
    padded_array[i] = static_cast<T>(0);
  }
  int start = 0;
  if (mode == "full") {
    start = short_size - 1;
  } else if (mode == "same") {
    start = short_size / 2;
  }
  for (int64_t i = 0; i < long_size; i++) {
    padded_array[start + i] = source_array[i];
  }
}

uint32_t CorrelateCpuKernel::Compute(CpuKernelContext &ctx) {
  Tensor *output = ctx.Output(0);
  CUST_KERNEL_CHECK_NULLPTR(ctx, output, KERNEL_STATUS_PARAM_INVALID, "Get output failed")
  auto a_type = ctx.Input(0)->GetDataType();
  auto v_type = ctx.Input(1)->GetDataType();
  calls_[DT_FLOAT16][DT_FLOAT16] = CorrelateCompute<float16, float16, float16>;
  calls_[DT_FLOAT16][DT_FLOAT] = CorrelateCompute<float16, float, float>;
  calls_[DT_FLOAT16][DT_DOUBLE] = CorrelateCompute<float16, double, double>;
  calls_[DT_FLOAT16][DT_COMPLEX64] = CorrelateComputeComplex<float16, complex64, complex64>;
  calls_[DT_FLOAT16][DT_COMPLEX128] = CorrelateComputeComplex<float16, complex128, complex128>;
  calls_[DT_FLOAT16][DT_INT8] = CorrelateCompute<float16, int8_t, float16>;
  calls_[DT_FLOAT16][DT_INT32] = CorrelateCompute<float16, int32_t, float16>;
  calls_[DT_FLOAT16][DT_INT16] = CorrelateCompute<float16, int16_t, float16>;
  calls_[DT_FLOAT16][DT_INT64] = CorrelateCompute<float16, int64_t, float16>;
  calls_[DT_FLOAT][DT_FLOAT16] = CorrelateCompute<float, float16, float>;
  calls_[DT_FLOAT][DT_FLOAT] = CorrelateCompute<float, float, float>;
  calls_[DT_FLOAT][DT_DOUBLE] = CorrelateCompute<float, double, double>;
  calls_[DT_FLOAT][DT_COMPLEX64] = CorrelateComputeComplex<float, complex64, complex64>;
  calls_[DT_FLOAT][DT_COMPLEX128] = CorrelateComputeComplex<float, complex128, complex128>;
  calls_[DT_FLOAT][DT_INT8] = CorrelateCompute<float, int8_t, float>;
  calls_[DT_FLOAT][DT_INT32] = CorrelateCompute<float, int32_t, float>;
  calls_[DT_FLOAT][DT_INT16] = CorrelateCompute<float, int16_t, float>;
  calls_[DT_FLOAT][DT_INT64] = CorrelateCompute<float, int64_t, float>;
  calls_[DT_DOUBLE][DT_FLOAT16] = CorrelateCompute<double, float16, double>;
  calls_[DT_DOUBLE][DT_FLOAT] = CorrelateCompute<double, float, double>;
  calls_[DT_DOUBLE][DT_DOUBLE] = CorrelateCompute<double, double, double>;
  calls_[DT_DOUBLE][DT_COMPLEX64] = CorrelateComputeComplex<double, complex64, complex128>;
  calls_[DT_DOUBLE][DT_COMPLEX128] = CorrelateComputeComplex<double, complex128, complex128>;
  calls_[DT_DOUBLE][DT_INT8] = CorrelateCompute<double, int8_t, double>;
  calls_[DT_DOUBLE][DT_INT32] = CorrelateCompute<double, int32_t, double>;
  calls_[DT_DOUBLE][DT_INT16] = CorrelateCompute<double, int16_t, double>;
  calls_[DT_DOUBLE][DT_INT64] = CorrelateCompute<double, int64_t, double>;
  calls_[DT_COMPLEX64][DT_FLOAT16] = CorrelateComputeComplex<complex64, float16, complex64>;
  calls_[DT_COMPLEX64][DT_FLOAT] = CorrelateComputeComplex<complex64, float, complex64>;
  calls_[DT_COMPLEX64][DT_DOUBLE] = CorrelateComputeComplex<complex64, double, complex128>;
  calls_[DT_COMPLEX64][DT_COMPLEX64] = CorrelateComputeComplex<complex64, complex64, complex64>;
  calls_[DT_COMPLEX64][DT_COMPLEX128] = CorrelateComputeComplex<complex64, complex128, complex128>;
  calls_[DT_COMPLEX64][DT_INT8] = CorrelateComputeComplex<complex64, int8_t, complex64>;
  calls_[DT_COMPLEX64][DT_INT32] = CorrelateComputeComplex<complex64, int32_t, complex64>;
  calls_[DT_COMPLEX64][DT_INT16] = CorrelateComputeComplex<complex64, int16_t, complex64>;
  calls_[DT_COMPLEX64][DT_INT64] = CorrelateComputeComplex<complex64, int64_t, complex64>;
  calls_[DT_COMPLEX128][DT_FLOAT16] = CorrelateComputeComplex<complex128, float16, complex128>;
  calls_[DT_COMPLEX128][DT_FLOAT] = CorrelateComputeComplex<complex128, float, complex128>;
  calls_[DT_COMPLEX128][DT_DOUBLE] = CorrelateComputeComplex<complex128, double, complex128>;
  calls_[DT_COMPLEX128][DT_COMPLEX64] = CorrelateComputeComplex<complex128, complex64, complex128>;
  calls_[DT_COMPLEX128][DT_COMPLEX128] = CorrelateComputeComplex<complex128, complex128, complex128>;
  calls_[DT_COMPLEX128][DT_INT8] = CorrelateComputeComplex<complex128, int8_t, complex128>;
  calls_[DT_COMPLEX128][DT_INT32] = CorrelateComputeComplex<complex128, int32_t, complex128>;
  calls_[DT_COMPLEX128][DT_INT16] = CorrelateComputeComplex<complex128, int16_t, complex128>;
  calls_[DT_COMPLEX128][DT_INT64] = CorrelateComputeComplex<complex128, int64_t, complex128>;
  calls_[DT_INT8][DT_FLOAT16] = CorrelateCompute<int8_t, float16, float16>;
  calls_[DT_INT8][DT_FLOAT] = CorrelateCompute<int8_t, float, float>;
  calls_[DT_INT8][DT_DOUBLE] = CorrelateCompute<int8_t, double, double>;
  calls_[DT_INT8][DT_COMPLEX64] = CorrelateComputeComplex<int8_t, complex64, complex64>;
  calls_[DT_INT8][DT_COMPLEX128] = CorrelateComputeComplex<int8_t, complex128, complex128>;
  calls_[DT_INT8][DT_INT8] = CorrelateCompute<int8_t, int8_t, float>;
  calls_[DT_INT8][DT_INT32] = CorrelateCompute<int8_t, int32_t, float>;
  calls_[DT_INT8][DT_INT16] = CorrelateCompute<int8_t, int16_t, float>;
  calls_[DT_INT8][DT_INT64] = CorrelateCompute<int8_t, int64_t, double>;
  calls_[DT_INT32][DT_FLOAT16] = CorrelateCompute<int32_t, float16, float16>;
  calls_[DT_INT32][DT_FLOAT] = CorrelateCompute<int32_t, float, float>;
  calls_[DT_INT32][DT_DOUBLE] = CorrelateCompute<int32_t, double, double>;
  calls_[DT_INT32][DT_COMPLEX64] = CorrelateComputeComplex<int32_t, complex64, complex64>;
  calls_[DT_INT32][DT_COMPLEX128] = CorrelateComputeComplex<int32_t, complex128, complex128>;
  calls_[DT_INT32][DT_INT8] = CorrelateCompute<int32_t, int8_t, float>;
  calls_[DT_INT32][DT_INT32] = CorrelateCompute<int32_t, int32_t, float>;
  calls_[DT_INT32][DT_INT16] = CorrelateCompute<int32_t, int16_t, float>;
  calls_[DT_INT32][DT_INT64] = CorrelateCompute<int32_t, int64_t, double>;
  calls_[DT_INT16][DT_FLOAT16] = CorrelateCompute<int16_t, float16, float16>;
  calls_[DT_INT16][DT_FLOAT] = CorrelateCompute<int16_t, float, float>;
  calls_[DT_INT16][DT_DOUBLE] = CorrelateCompute<int16_t, double, double>;
  calls_[DT_INT16][DT_COMPLEX64] = CorrelateComputeComplex<int16_t, complex64, complex64>;
  calls_[DT_INT16][DT_COMPLEX128] = CorrelateComputeComplex<int16_t, complex128, complex128>;
  calls_[DT_INT16][DT_INT8] = CorrelateCompute<int16_t, int8_t, float>;
  calls_[DT_INT16][DT_INT32] = CorrelateCompute<int16_t, int32_t, float>;
  calls_[DT_INT16][DT_INT16] = CorrelateCompute<int16_t, int16_t, float>;
  calls_[DT_INT16][DT_INT64] = CorrelateCompute<int16_t, int64_t, double>;
  calls_[DT_INT64][DT_FLOAT16] = CorrelateCompute<int64_t, float16, float16>;
  calls_[DT_INT64][DT_FLOAT] = CorrelateCompute<int64_t, float, float>;
  calls_[DT_INT64][DT_DOUBLE] = CorrelateCompute<int64_t, double, double>;
  calls_[DT_INT64][DT_COMPLEX64] = CorrelateComputeComplex<int64_t, complex64, complex64>;
  calls_[DT_INT64][DT_COMPLEX128] = CorrelateComputeComplex<int64_t, complex128, complex128>;
  calls_[DT_INT64][DT_INT8] = CorrelateCompute<int64_t, int8_t, double>;
  calls_[DT_INT64][DT_INT32] = CorrelateCompute<int64_t, int32_t, double>;
  calls_[DT_INT64][DT_INT16] = CorrelateCompute<int64_t, int16_t, double>;
  calls_[DT_INT64][DT_INT64] = CorrelateCompute<int64_t, int64_t, double>;
  return calls_[a_type][v_type](ctx);
}

template <typename T_in>
void CastToComplex(T_in *in, complex64 *out) {
  float realValue = static_cast<float>(*in);
  *out = complex64(realValue, 0.0f);
}

template <typename T_in>
void CastToComplex(T_in *in, complex128 *out) {
  double realValue = static_cast<double>(*in);
  *out = complex128(realValue, 0.0);
}

void CastToComplex(complex64 *in, complex64 *out) { *out = static_cast<complex64>(*in); }

void CastToComplex(complex128 *in, complex64 *out) { *out = static_cast<complex64>(*in); }

void CastToComplex(complex64 *in, complex128 *out) { *out = static_cast<complex128>(*in); }

void CastToComplex(complex128 *in, complex128 *out) { *out = static_cast<complex128>(*in); }

template <typename T_a, typename T_v, typename T_out>
uint32_t CorrelateCpuKernel::CorrelateCompute(CpuKernelContext &ctx) {
  T_a *a_array = reinterpret_cast<T_a *>(ctx.Input(0)->GetData());
  T_v *v_array = reinterpret_cast<T_v *>(ctx.Input(1)->GetData());
  T_out *out_array = reinterpret_cast<T_out *>(ctx.Output(0)->GetData());
  CUST_KERNEL_CHECK_NULLPTR(ctx, a_array, KERNEL_STATUS_PARAM_INVALID, "[Correlate] Get input a failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, v_array, KERNEL_STATUS_PARAM_INVALID, "[Correlate] Get input v failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, out_array, KERNEL_STATUS_PARAM_INVALID, "[Correlate] Get output failed.");

  AttrValue *attr = ctx.GetAttr("mode");
  std::string mode = attr->GetString();
  int64_t a_dims = ctx.Input(0)->GetTensorShape()->GetDimSizes().size();
  int64_t v_dims = ctx.Input(1)->GetTensorShape()->GetDimSizes().size();
  if (a_dims != 1 || v_dims != 1) {
    CUST_KERNEL_LOG_ERROR(ctx, "the dimension of 'a' and 'v' should be 1-D, but got 'a' at %ld-D and 'u' at %ld-D",
                          a_dims, v_dims);
    return KERNEL_STATUS_INNER_ERROR;
  }
  int64_t a_size = ctx.Input(0)->GetTensorShape()->GetDimSizes()[0];
  int64_t v_size = ctx.Input(1)->GetTensorShape()->GetDimSizes()[0];
  if (a_size == 0 || v_size == 0) {
    CUST_KERNEL_LOG_ERROR(ctx, "input 'a' and 'v' should not be empty, but got 'a' at (%ld) and 'u' at (%ld)", a_size,
                          v_size);
    return KERNEL_STATUS_INNER_ERROR;
  }
  bool a_ge_v = a_size >= v_size;
  int64_t long_size = v_size;
  int64_t short_size = a_size;
  if (a_ge_v) {
    long_size = a_size;
    short_size = v_size;
  }

  // step0: cast input dtype to output dtype
  T_out *casted_a_array = static_cast<T_out *>(malloc(sizeof(T_out) * a_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, casted_a_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [casted_a_array] failed!")
  T_out *casted_v_array = static_cast<T_out *>(malloc(sizeof(T_out) * v_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, casted_v_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [casted_v_array] failed!")
  for (int64_t i = 0; i < a_size; i++) {
    casted_a_array[i] = static_cast<T_out>(a_array[i]);
  }
  for (int64_t i = 0; i < v_size; i++) {
    casted_v_array[i] = static_cast<T_out>(v_array[i]);
  }

  // step1: get padded array witch depend on mode
  int64_t out_size = long_size - short_size + 1;
  int64_t padded_long_size = long_size;
  if (mode == "same") {
    padded_long_size = long_size + short_size - 1;
    out_size = long_size;
  } else if (mode == "full") {
    padded_long_size = long_size + 2 * (short_size - 1);
    out_size = long_size + short_size - 1;
  }
  T_out *long_array = static_cast<T_out *>(malloc(sizeof(T_out) * padded_long_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, long_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [long_array] failed!")

  T_out *short_array;
  if (a_ge_v) {
    short_array = casted_v_array;
    CorrelatePad<T_out>(casted_a_array, long_array, padded_long_size, long_size, short_size, mode);
  } else {
    short_array = casted_a_array;
    CorrelatePad<T_out>(casted_v_array, long_array, padded_long_size, long_size, short_size, mode);
  }

  uint32_t minCoreNum = 1;
  int64_t maxCoreNum = std::max(minCoreNum, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
  if (maxCoreNum > out_size) {
    maxCoreNum = out_size;
  }

  auto shardConv = [&long_array, &short_array, &out_array, short_size](int64_t start, int64_t end) {
    for (int64_t out_id = start; out_id < end; ++out_id) {
      T_out sum_temp = static_cast<T_out>(0);
      for (int64_t dot_id = 0; dot_id < short_size; dot_id++) {
        sum_temp += long_array[out_id + dot_id] * short_array[dot_id];
      }
      out_array[out_id] = sum_temp;
    }
  };
  CUST_KERNEL_HANDLE_ERROR(ctx, CpuKernelUtils::ParallelFor(ctx, out_size, out_size / maxCoreNum, shardConv),
                           "Correlate Compute failed.");
  // step3: if a is shorter than v, then we should reverse the result
  if (!a_ge_v) {
    for (int i = 0; i < out_size / 2; i++) {
      std::swap(out_array[i], out_array[out_size - 1 - i]);
    }
  }

  free(long_array);
  free(casted_a_array);
  free(casted_v_array);
  long_array = nullptr;
  short_array = nullptr;
  casted_a_array = nullptr;
  casted_v_array = nullptr;
  return KERNEL_STATUS_OK;
}

template <typename T_a, typename T_v, typename T_out>
uint32_t CorrelateCpuKernel::CorrelateComputeComplex(CpuKernelContext &ctx) {
  T_a *a_array = reinterpret_cast<T_a *>(ctx.Input(0)->GetData());
  T_v *v_array = reinterpret_cast<T_v *>(ctx.Input(1)->GetData());
  T_out *out_array = reinterpret_cast<T_out *>(ctx.Output(0)->GetData());
  CUST_KERNEL_CHECK_NULLPTR(ctx, a_array, KERNEL_STATUS_PARAM_INVALID, "[Correlate] Get input a failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, v_array, KERNEL_STATUS_PARAM_INVALID, "[Correlate] Get input v failed.");
  CUST_KERNEL_CHECK_NULLPTR(ctx, out_array, KERNEL_STATUS_PARAM_INVALID, "[Correlate] Get output failed.");

  AttrValue *attr = ctx.GetAttr("mode");
  std::string mode = attr->GetString();
  int64_t a_size = ctx.Input(0)->GetTensorShape()->GetDimSizes()[0];
  int64_t v_size = ctx.Input(1)->GetTensorShape()->GetDimSizes()[0];
  bool a_ge_v = a_size >= v_size;
  int64_t long_size = v_size;
  int64_t short_size = a_size;
  if (a_ge_v) {
    long_size = a_size;
    short_size = v_size;
  }

  T_out *casted_a_array = static_cast<T_out *>(malloc(sizeof(T_out) * a_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, casted_a_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [casted_a_array] failed!")
  T_out *casted_v_array = static_cast<T_out *>(malloc(sizeof(T_out) * v_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, casted_v_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [casted_v_array] failed!")
  for (int64_t i = 0; i < a_size; i++) {
    CastToComplex(a_array + i, casted_a_array + i);
  }
  for (int64_t i = 0; i < v_size; i++) {
    CastToComplex(v_array + i, casted_v_array + i);
  }

  // step0: get conjugate v
  T_out *conj_v_array = static_cast<T_out *>(malloc(sizeof(T_out) * v_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, conj_v_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [conj_v_array] failed!")
  for (int64_t i = 0; i < v_size; i++) {
    conj_v_array[i] = static_cast<T_out>(std::conj(casted_v_array[i]));
  }

  // step1: get padded array witch depend on mode
  int64_t out_size = long_size - short_size + 1;
  int64_t padded_long_size = long_size;
  if (mode == "same") {
    padded_long_size = long_size + short_size - 1;
    out_size = long_size;
  } else if (mode == "full") {
    padded_long_size = long_size + 2 * (short_size - 1);
    out_size = long_size + short_size - 1;
  }
  T_out *long_array = static_cast<T_out *>(malloc(sizeof(T_out) * padded_long_size));
  CUST_KERNEL_CHECK_NULLPTR(ctx, long_array, KERNEL_STATUS_PARAM_INVALID,
                            "[Correlate] Malloc memory [long_array] failed!")
  T_out *short_array;
  if (a_ge_v) {
    short_array = conj_v_array;
    CorrelatePad<T_out>(casted_a_array, long_array, padded_long_size, long_size, short_size, mode);
  } else {
    short_array = casted_a_array;
    CorrelatePad<T_out>(conj_v_array, long_array, padded_long_size, long_size, short_size, mode);
  }

  uint32_t minCoreNum = 1;
  int64_t maxCoreNum = std::max(minCoreNum, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
  if (maxCoreNum > out_size) {
    maxCoreNum = out_size;
  }

  auto shardConv = [&long_array, &short_array, &out_array, short_size](int64_t start, int64_t end) {
    for (int64_t out_id = start; out_id < end; ++out_id) {
      T_out sum_temp = static_cast<T_out>(0);
      for (int64_t dot_id = 0; dot_id < short_size; dot_id++) {
        sum_temp += long_array[out_id + dot_id] * short_array[dot_id];
      }
      out_array[out_id] = sum_temp;
    }
  };
  CUST_KERNEL_HANDLE_ERROR(ctx, CpuKernelUtils::ParallelFor(ctx, out_size, out_size / maxCoreNum, shardConv),
                           "Correlate Compute failed.");
  // step3: if a is shorter than v, then we should reverse the result
  if (a_ge_v == false) {
    for (int i = 0; i < out_size / 2; i++) {
      std::swap(out_array[i], out_array[out_size - 1 - i]);
    }
  }

  free(long_array);
  free(conj_v_array);
  free(casted_a_array);
  free(casted_v_array);
  long_array = nullptr;
  short_array = nullptr;
  conj_v_array = nullptr;
  casted_a_array = nullptr;
  casted_v_array = nullptr;
  return KERNEL_STATUS_OK;
}

REGISTER_MS_CPU_KERNEL(kCorrelate, CorrelateCpuKernel);
}  // namespace aicpu
