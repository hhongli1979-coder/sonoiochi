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
#include "plugin/device/gpu/kernel/cuda_impl/sponge/pme/pme_ccl_impl.cuh"
#include <nppi_filtering_functions.h>
#include <cupti.h>

NppStreamContext makeNppStreamContext(cudaStream_t stream) {
  NppStreamContext npp_stream_context;

  // hStream
  npp_stream_context.hStream = stream;
  cudaStreamGetFlags(npp_stream_context.hStream, &npp_stream_context.nStreamFlags);

  // device_id
  // // CUcontext stream_context;
  // // cuStreamGetCtx(stream, &stream_context);
  // // cuCtxSetCurrent(stream_context);

  CUdevice device_id;
  cuCtxGetDevice(&device_id);
  npp_stream_context.nCudaDeviceId = device_id;

  // device properties
  cudaDeviceProp oDeviceProperties;
  cudaGetDeviceProperties(&oDeviceProperties, npp_stream_context.nCudaDeviceId);
  npp_stream_context.nMultiProcessorCount = oDeviceProperties.multiProcessorCount;
  npp_stream_context.nMaxThreadsPerMultiProcessor = oDeviceProperties.maxThreadsPerMultiProcessor;
  npp_stream_context.nMaxThreadsPerBlock = oDeviceProperties.maxThreadsPerBlock;
  npp_stream_context.nSharedMemPerBlock = oDeviceProperties.sharedMemPerBlock;

  cudaDeviceGetAttribute(&npp_stream_context.nCudaDevAttrComputeCapabilityMajor,
                          cudaDevAttrComputeCapabilityMajor,
                          npp_stream_context.nCudaDeviceId);

  cudaDeviceGetAttribute(&npp_stream_context.nCudaDevAttrComputeCapabilityMinor,
                          cudaDevAttrComputeCapabilityMinor,
                          npp_stream_context.nCudaDeviceId);


  return npp_stream_context;
}



template <typename T>
void PMECCL(T *input_tensor, uint32_t *output_tensor,
  const NppiSize roi_size, Npp8u *ccl_buffer, Npp8u *compress_buffer, cudaStream_t stream) {
  NppStreamContext npp_stream_context = makeNppStreamContext(stream);
  nppiLabelMarkersUF_8u32u_C1R_Ctx(
    input_tensor,  roi_size.width * sizeof(Npp8u),
    output_tensor, roi_size.width * sizeof(Npp32u),
    roi_size, nppiNormInf, ccl_buffer, npp_stream_context);
  int max_id;
  nppiCompressMarkerLabelsUF_32u_C1IR_Ctx(
    output_tensor, roi_size.width * sizeof(Npp32u),
    roi_size, roi_size.width*roi_size.height, &max_id, compress_buffer, npp_stream_context);

  return;
}

template void PMECCL<uint8_t>(
  uint8_t *input_tensor, uint32_t *output_tensor,
  const NppiSize roi_size, Npp8u *ccl_buffer, Npp8u *compress_buffer, cudaStream_t stream);
