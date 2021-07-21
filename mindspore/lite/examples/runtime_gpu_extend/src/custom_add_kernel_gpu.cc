/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "src/custom_common.h"
#include "include/errorcode.h"
#include "include/registry/kernel_interface.h"
#include "include/registry/register_kernel.h"
#include "include/OpenCLRuntimeWrapper.h"
#include "cl/arithmetic.cl.inc"
#include "include/api/data_type.h"
#include "arm_neon.h"

#define UP_DIV(x, y) (((x) + (y) - (1)) / (y))
#define C4NUM 4

namespace mindspore {
namespace custom_gpu_demo {

template <typename SrcT, typename DstT>
void Broadcast2GpuShape(DstT *dst, const SrcT *src, int src_num) {
  if (src == nullptr || src_num <= 0) {
    return;
  }
  auto *N = dst;
  auto *H = dst + 1;
  auto *W = dst + 2;
  auto *C = dst + 3;
  if (src_num == 1) {  // 1 1 1 C
    *C = src[0];
  } else if (src_num == 2) {  // N 1 1 C
    *N = src[0];
    *C = src[1];
  } else if (src_num == 3) {  // N 1 W C
    *N = src[0];
    *W = src[1];
    *C = src[2];
  } else if (src_num == 4) {  // N H W C
    *N = src[0];
    *H = src[1];
    *W = src[2];
    *C = src[3];
  } else if (src_num > 4) {
    std::cerr << "GPU doesn't support ndim>=" << src_num;
  }
}

template <typename SrcT, typename DstT>
void Broadcast2GpuShape(DstT *dst, const SrcT *src, int src_num, DstT default_value) {
  for (int i = 0; i < 4; ++i) {
    dst[i] = default_value;
  }
  if (src == nullptr || src_num <= 0) {
    return;
  }
  Broadcast2GpuShape(dst, src, src_num);
}

struct GpuTensorInfo {
  GpuTensorInfo() = default;
  explicit GpuTensorInfo(const MSTensor *tensor) {
    if (tensor == nullptr) {
      return;
    }
    auto shape_ori = tensor->Shape();
    NDim = shape_ori.size();
    int64_t shape[4];
    Broadcast2GpuShape(shape, shape_ori.data(), shape_ori.size(), 1l);
    N = shape[0];
    H = shape[1];
    W = shape[2];
    C = shape[3];
    Slice = UP_DIV(C, C4NUM);
    FLT_size = tensor->DataType() == mindspore::DataType::kNumberTypeFloat16 ? sizeof(cl_half) : sizeof(cl_float);
    FLT4_size = FLT_size * 4;
    if (W * Slice <= lite::opencl::GetMaxImage2DWidth()) {
      height = N * H;
      width = W * Slice;
    } else {
      height = N * H * W;
      width = Slice;
      if (height > lite::opencl::GetMaxImage2DHeight()) {
        height = -1;
        width = -1;
      }
    }

    ElementsNum = N * H * W * C;
    ElementsC4Num = N * H * W * Slice * C4NUM;
    OriginSize = ElementsNum * FLT_size;
    Image2DSize = height * width * FLT4_size;
  }
  size_t N{1};
  size_t H{1};
  size_t W{1};
  size_t C{1};
  size_t Slice{};
  size_t width{};
  size_t height{};
  size_t FLT_size{4};
  size_t FLT4_size{16};
  size_t ElementsNum{};
  size_t ElementsC4Num{};
  size_t OriginSize{};
  size_t Image2DSize{};
  size_t NDim{};
};


void PackNHWCToNHWC4(void *src, void *dst, bool src_is_fp16,
                     bool dst_is_fp16,
                     const GpuTensorInfo &tensor,
                     int data_type = kNumberTypeFloat32) {
  auto src_fp16 = reinterpret_cast<float16_t *>(src);
  auto src_fp32 = reinterpret_cast<float32_t *>(src);
  auto src_int32 = reinterpret_cast<int32_t *>(src);
  auto dst_fp16 = reinterpret_cast<float16_t *>(dst);
  auto dst_fp32 = reinterpret_cast<float32_t *>(dst);
  auto dst_int32 = reinterpret_cast<int32_t *>(dst);
  for (int n = 0, src_idx = 0; n < tensor.N; n++) {
    for (int h = 0; h < tensor.H; ++h) {
      for (int w = 0; w < tensor.W; ++w) {
        for (int c = 0; c < tensor.C; ++c, ++src_idx) {
          int dst_idx = ((n * tensor.H + h) * tensor.W + w) * tensor.Slice * C4NUM + c;
          if (data_type == kNumberTypeInt32) {
            dst_int32[dst_idx] = src_int32[src_idx];
          } else if (dst_is_fp16) {
            dst_fp16[dst_idx] = src_is_fp16 ? src_fp16[src_idx] : static_cast<float16_t>(src_fp32[src_idx]);
          } else {
            dst_fp32[dst_idx] = src_is_fp16 ? static_cast<float32_t>(src_fp16[src_idx]) : src_fp32[src_idx];
          }
        }
      }
    }
  }
  // scalar
  if (tensor.ElementsNum == 1) {
    if (dst_is_fp16) {
      dst_fp16[3] = dst_fp16[2] = dst_fp16[1] = dst_fp16[0];
    } else {
      dst_fp32[3] = dst_fp32[2] = dst_fp32[1] = dst_fp32[0];
    }
  }
}

class CustomAddKernel : public kernel::Kernel {
 public:
  CustomAddKernel(const std::vector<MSTensor> &inputs, const std::vector<MSTensor> &outputs,
                  const schema::Primitive *primitive, const mindspore::Context *ctx)
      : Kernel(inputs, outputs, primitive, ctx) {}
  // Prepare will be called during graph compilation
  int Prepare() override {
    std::string kernel_name_ = "ElementAdd";
    std::string program_name = "Arithmetic";
    std::string source = arithmetic_source;
    if (!lite::opencl::LoadSource(program_name, source)) {
      std::cerr << "Load source failed.";
      return lite::RET_ERROR;
    }
    auto fp16_enable = lite::opencl::GetFp16Enable();
    std::vector<std::string> build_options_ext;

    if (fp16_enable) {
      build_options_ext = {" -DFLT4=half4 -DWRITE_IMAGE=write_imageh -DREAD_IMAGE=read_imageh"};
    } else {
      build_options_ext = {" -DFLT4=float4 -DWRITE_IMAGE=write_imagef -DREAD_IMAGE=read_imagef "};
    }
    int error_code = lite::opencl::BuildKernel(kernel_, program_name, kernel_name_, build_options_ext);
    if (error_code != lite::RET_OK) {
      return error_code;
    }

    auto out_shape = GpuTensorInfo(&outputs_[0]);
    local_range_ = cl::NullRange;
    global_range_ = cl::NDRange(out_shape.width, out_shape.height);

    for (int i = 0; i < inputs_.size(); ++i) {
      auto &in_tensor = inputs_.at(i);
      GpuTensorInfo in_shape = GpuTensorInfo(&in_tensor);
      if (in_tensor.IsConst()) {
        std::vector<char> weight(in_shape.Image2DSize, 0);
        bool src_is_fp16 = in_tensor.DataType() == mindspore::DataType::kNumberTypeFloat16;
        PackNHWCToNHWC4(in_tensor.MutableData(),
                        weight.data(),
                        src_is_fp16, fp16_enable, in_shape);
        size_t dtype = fp16_enable ? CL_HALF_FLOAT : CL_FLOAT;
        auto weight_ptr = lite::opencl::Malloc(in_shape.width, in_shape.height, dtype, weight.data());
        if (weight_ptr == nullptr) {
          std::cerr << "Malloc fail.";
          return lite::RET_ERROR;
        }
        weight_ptrs_.push_back(weight_ptr);
      } else {
        weight_ptrs_.push_back(nullptr);
      }
    }

    int arg_idx = 3;
    cl_int2 output_shape{static_cast<int>(global_range_[0]), static_cast<int>(global_range_[1])};
    lite::opencl::SetKernelArg(kernel_, arg_idx++, output_shape);

    std::cout<< kernel_name_ << " Init Done!";
    return lite::RET_OK;
  }

  // Execute is called to compute.
  int Execute() override {
    if (inputs_.size() != 2) {
      return lite::RET_PARAM_INVALID;
    }
    PreProcess();
    std::cout << this->name() << " Running!";
    auto input_0_ptr = weight_ptrs_[0] == nullptr ? inputs_[0].MutableData() : weight_ptrs_[0];
    auto input_1_ptr = weight_ptrs_[1] == nullptr ? inputs_[1].MutableData() : weight_ptrs_[1];
    int arg_idx = 0;
    lite::opencl::SetKernelArg(kernel_, arg_idx++, input_0_ptr);
    lite::opencl::SetKernelArg(kernel_, arg_idx++, input_1_ptr);
    lite::opencl::SetKernelArg(kernel_, arg_idx++, outputs_[0].MutableData());
    lite::opencl::RunKernel(kernel_, global_range_, local_range_, nullptr, &event_);

    return lite::RET_OK;
  }

  int CheckSpecs() {
    for (auto &tensor : inputs_) {
      if (tensor.DataType() != DataType::kNumberTypeFloat32 && tensor.DataType() != DataType::kNumberTypeFloat16) {
        std::cerr << "ArithmeticOpenCLKernel only support fp32/fp16 input";
        return lite::RET_ERROR;
      }
    }
    for (auto &tensor : outputs_) {
      if (tensor.DataType() != DataType::kNumberTypeFloat32 && tensor.DataType() != DataType::kNumberTypeFloat16) {
        std::cerr << "ArithmeticOpenCLKernel only support fp32/fp16 output";
        return lite::RET_ERROR;
      }
    }

    if (inputs_.size() != 2 || outputs_.size() != 1) {
      std::cerr << "in size: " << inputs_.size() << ", out size: " << outputs_.size();
      return lite::RET_ERROR;
    }

    return lite::RET_OK;
  }

  // Resize is used to update some parameters if current node can change along with inputs.
  int ReSize() override {
    if (common::CheckOutputs(outputs_) == lite::RET_OK) {
      return lite::RET_OK;
    }

    auto ret = kernel::RegisterKernelInterface::GetKernelInterface({}, primitive_)->Infer(&inputs_, &outputs_, primitive_);
    if (ret != lite::RET_OK) {
      std::cerr << "infer failed." << std::endl;
      return lite::RET_ERROR;
    }
    ret = CheckSpecs();
    if (ret != lite::RET_OK) {
      std::cerr << "ReSize failed for check kernel specs!";
      return ret;
    }
    ret = Prepare();
    if (ret != lite::RET_OK) {
      std::cerr << "ReSize failed for kernel prepare!";
      return ret;
    }
    return lite::RET_OK;
  }

 private:
  cl::Kernel kernel_;
  cl::Event event_;
  cl::NDRange global_range_{cl::NullRange};
  cl::NDRange local_range_{cl::NullRange};
  std::vector<void *> weight_ptrs_;

  int PreProcess() {
    int ret;
    ret = ReSize();
    if (ret != lite::RET_OK) {
      return ret;
    }
    for (auto i = 0; i < outputs_.size(); ++i) {
      auto *output = &outputs_.at(i);
      auto img_info = GpuTensorInfo(output);
      size_t img_dtype = CL_FLOAT;
      switch (output->DataType()) {
        case DataType::kNumberTypeFloat32: {
          img_dtype = CL_FLOAT;
          break;
        }
        case DataType::kNumberTypeInt32: {
          img_dtype = CL_SIGNED_INT32;
          break;
        }
        case DataType::kNumberTypeFloat16: {
          img_dtype = CL_HALF_FLOAT;
          break;
        }
        case DataType::kNumberTypeInt8: {
          img_dtype = CL_SIGNED_INT8;
          break;
        }
        default: {
          std::cerr << "Unsupported data_type.";
          return lite::RET_ERROR;
        }
      }
      auto data_ptr = lite::opencl::Malloc(img_info.width, img_info.height, img_dtype);
      if (data_ptr == nullptr) {
        std::cerr << "Malloc data failed";
        return lite::RET_ERROR;
      }
      output->SetData(data_ptr);
      output->SetAllocator(lite::opencl::GetAllocator());
    }
    return lite::RET_OK;
  }
};

std::shared_ptr<kernel::Kernel> CustomAddCreator(const std::vector<MSTensor> &inputs, const std::vector<MSTensor> &outputs,
                                         const schema::Primitive *primitive, const mindspore::Context *ctx) {
  return std::make_shared<CustomAddKernel>(inputs, outputs, primitive, ctx);
}

}  // namespace custom_gpu_demo
REGISTER_CUSTOM_KERNEL(GPU, Tutorial, kNumberTypeFloat32, Custom_Add, custom_gpu_demo::CustomAddCreator)
}  // namespace mindspore
