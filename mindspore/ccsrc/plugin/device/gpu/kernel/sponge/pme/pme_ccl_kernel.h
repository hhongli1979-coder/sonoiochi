/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPONGE_PME_PME_CCL_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_SPONGE_PME_PME_CCL_KERNEL_H_
#include <cuda_runtime_api.h>
#include <nppi_filtering_functions.h>
#include <vector>
#include <string>
#include <map>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/cuda_common.h"
#include "plugin/device/gpu/kernel/cuda_impl/sponge/pme/pme_ccl_impl.cuh"
namespace mindspore {
namespace kernel {
template <typename T>
class PMECCLGpuKernelMod : public DeprecatedNativeGpuKernelMod {
 public:
  PMECCLGpuKernelMod() = default;
  ~PMECCLGpuKernelMod() override = default;

  bool Init(const CNodePtr &kernel_node) override {
    dim_size_H = static_cast<int>(GetAttr<int64_t>(kernel_node, "dim_size_H"));
    dim_size_W = static_cast<int>(GetAttr<int64_t>(kernel_node, "dim_size_W"));

    roi_size = {dim_size_W, dim_size_H};

    npp_status = nppiLabelMarkersUFGetBufferSize_32u_C1R(roi_size, &ccl_buffer_size);
    assert(npp_status == NPP_NO_ERROR);
    cudaMalloc(reinterpret_cast<void **>(&ccl_buffer), ccl_buffer_size);

    npp_status = nppiCompressMarkerLabelsGetBufferSize_32u_C1R(dim_size_H * dim_size_W, &compress_buffer_size);
    assert(npp_status == NPP_NO_ERROR);
    cudaMalloc(reinterpret_cast<void **>(&compress_buffer), compress_buffer_size);

    InitSizeLists();
    return true;
  }

  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
    auto input_tensor = GetDeviceAddress<T>(inputs, 0);
    auto output_tensor = GetDeviceAddress<uint32_t>(outputs, 0);

    PMECCL<T>(input_tensor, output_tensor, roi_size, ccl_buffer, compress_buffer,
              reinterpret_cast<cudaStream_t>(stream_ptr));
    return true;
  }

 protected:
  void InitSizeLists() override {
    input_size_list_.push_back(dim_size_H * dim_size_W * sizeof(T));
    output_size_list_.push_back(dim_size_H * dim_size_W * sizeof(uint32_t));
  }

 private:
  int dim_size_H;
  int dim_size_W;

  NppiSize roi_size;

  // device buffer
  int ccl_buffer_size, compress_buffer_size;
  Npp8u *ccl_buffer, *compress_buffer;

  NppStatus npp_status;
};
}  // namespace kernel
}  // namespace mindspore
#endif
