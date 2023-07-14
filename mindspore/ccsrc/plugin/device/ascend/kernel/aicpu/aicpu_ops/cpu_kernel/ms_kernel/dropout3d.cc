/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021. All rights reserved.
 * Description:
 */

#include "cpu_kernel/ms_kernel/dropout3d.h"

#include <securec.h>
#include <random>
#include <chrono>
#include <algorithm>

#include "cpu_kernel/inc/cpu_types.h"
#include "common/kernel_log.h"
#include "cpu_kernel/common/status.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace {
const char *Dropout3d = "Dropout3D";
}

namespace aicpu {

template <typename T>
static uint32_t CalDropout3d(float p, std::vector<void *> &ioAddrs_, std::vector<int64_t> &shape) {
  // inputs
  T *input = reinterpret_cast<T *>(ioAddrs_[0]);
  // outputs
  T *output = reinterpret_cast<T *>(ioAddrs_[1]);
  bool *mask = reinterpret_cast<bool *>(ioAddrs_[2]);

  int64_t N = shape[0];
  int64_t C = shape[1];
  int64_t D = shape[2];
  int64_t H = shape[3];
  int64_t W = shape[4];

  size_t channel_num = N * C;
  size_t channel_size = D * H * W;
  size_t data_num = channel_num * channel_size;
  if (INT64_MAX / channel_num < channel_size) {
    KERNEL_LOG_ERROR("channel_num is out of range!");
    return KERNEL_STATUS_PARAM_INVALID;
  }

  if (p > 1 || p < 0) {
    KERNEL_LOG_ERROR("dropout probability must be between 0 and 1, but got %f", p);
    return KERNEL_STATUS_PARAM_INVALID;
  } else if (p == 0) {
    auto ret = memcpy_s(output, data_num * sizeof(T), input, data_num * sizeof(T));
    KERNEL_CHECK_FALSE((ret == EOK), KERNEL_STATUS_PARAM_INVALID, "Dropout3d memcpy_s failed.");
    std::fill(&mask[0], &mask[data_num], true);
    return KERNEL_STATUS_OK;
  } else if (p == 1) {
    auto ret = memset_s(output, data_num * sizeof(T), 0x00, data_num * sizeof(T));
    KERNEL_CHECK_FALSE((ret == EOK), KERNEL_STATUS_PARAM_INVALID, "Dropout3d memset_s failed.");
    std::fill(&mask[0], &mask[data_num], false);
    return KERNEL_STATUS_OK;
  }

  long seed = std::chrono::system_clock::now().time_since_epoch().count();
  std::mt19937 g(seed);
  std::bernoulli_distribution b(p);

  for (int i = 0; i < static_cast<int>(channel_num); ++i) {
    bool drop = b(g);
    if (drop) {
      auto ret = memset_s(output + channel_size * i, channel_size * sizeof(T), 0x00, channel_size * sizeof(T));
      KERNEL_CHECK_FALSE((ret == EOK), KERNEL_STATUS_PARAM_INVALID, "Dropout3d memset_s failed.");
      std::fill(&mask[channel_size * i], &mask[channel_size * (i + 1)], false);
    } else {
      for (int j = 0; j < static_cast<int>(channel_size); ++j) {
        size_t id = channel_size * i + j;
        if (typeid(T).name() == typeid(Eigen::half).name()) {
          output[id] = input[id] / static_cast<T>(1 - p);
        } else {
          output[id] = input[id] / static_cast<T>(1 - p);
        }
        mask[id] = true;
      }
    }
  }
  return KERNEL_STATUS_OK;
}

uint32_t Dropout3dMsCpuKernel::Compute(CpuKernelContext &ctx) {
  uint32_t res = GetInputAndCheck(ctx);
  if (res != KERNEL_STATUS_OK) {
    return res;
  }

  std::map<int, std::function<uint32_t(float, std::vector<void *> &, std::vector<int64_t> &)>> calls;
  calls[DT_FLOAT16] = CalDropout3d<Eigen::half>;
  calls[DT_FLOAT] = CalDropout3d<float>;
  calls[DT_DOUBLE] = CalDropout3d<double>;
  calls[DT_INT8] = CalDropout3d<int8_t>;
  calls[DT_INT16] = CalDropout3d<int16_t>;
  calls[DT_INT32] = CalDropout3d<int32_t>;
  calls[DT_INT64] = CalDropout3d<int64_t>;
  calls[DT_UINT8] = CalDropout3d<uint8_t>;
  calls[DT_UINT16] = CalDropout3d<uint16_t>;
  calls[DT_UINT32] = CalDropout3d<uint32_t>;
  calls[DT_UINT64] = CalDropout3d<uint64_t>;
  calls[DT_BOOL] = CalDropout3d<bool>;

  auto iter = calls.find(input_dtype_);
  if (iter == calls.end()) {
    KERNEL_LOG_ERROR("Dropout3d op don't support index tensor types: %s", typeid(input_dtype_).name());
    return KERNEL_STATUS_PARAM_INVALID;
  }

  return iter->second(p_, ioAddrs_, input_shape_);
}

uint32_t Dropout3dMsCpuKernel::GetInputAndCheck(CpuKernelContext &ctx) {
  AttrValue *keep_prob = ctx.GetAttr("keep_prob");
  KERNEL_CHECK_NULLPTR(keep_prob, KERNEL_STATUS_PARAM_INVALID, "get attr:keep_prob failed.");
  p_ = 1 - keep_prob->GetFloat();

  // get input_tensor
  Tensor *input_tensor = ctx.Input(0);
  if (input_tensor == nullptr) {
    KERNEL_LOG_ERROR("Dropout3dMsCpuKernel::get input:0 failed");
    return KERNEL_STATUS_PARAM_INVALID;
  }
  input_dtype_ = static_cast<DataType>(input_tensor->GetDataType());

  std::shared_ptr<TensorShape> input_shape = input_tensor->GetTensorShape();
  KERNEL_CHECK_FALSE((input_shape->GetDims() == 5), KERNEL_STATUS_PARAM_INVALID, "Dropout3d input tensor must be 5-D.");
  input_shape_ = input_shape->GetDimSizes();

  Tensor *output_tensor = ctx.Output(0);
  ioAddrs_.push_back(reinterpret_cast<void *>(input_tensor->GetData()));
  ioAddrs_.push_back(reinterpret_cast<void *>(output_tensor->GetData()));
  ioAddrs_.push_back(reinterpret_cast<void *>(ctx.Output(1)->GetData()));
  KERNEL_CHECK_FALSE((ioAddrs_.size() == 3), KERNEL_STATUS_PARAM_INVALID, "The size of ioAddrs_ must be 3.");
  return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(Dropout3d, Dropout3dMsCpuKernel);
}  // namespace aicpu
