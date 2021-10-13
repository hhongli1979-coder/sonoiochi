/**
* Copyright 2019 Huawei Technologies Co., Ltd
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

#include "src/runtime/kernel/opencl/kernel/gl_to_cl.h"
#include <map>
#include <string>
#include "include/errorcode.h"
#include "src/kernel_registry.h"
#include "src/runtime/kernel/opencl/cl/gl_to_cl.cl.inc"

namespace mindspore::kernel {
int GLToCLOpenCLKernel::CheckSpecs() {
  return RET_OK;
}

int GLToCLOpenCLKernel::PreProcess() {
  std::cout << "preprocess for kernel" << this->name() << std::endl;
  if(this->out_mem_type_ == lite::opencl::MemType::IMG)
    return OpenCLKernel::PreProcess();
  std::cout << "preprocess for kernel" << this->name() << "CLMEM to GLTexture" << std::endl;
  auto ret = ReSize();
  if (ret != RET_OK) {
    return ret;
  }
  return RET_OK;
}

int GLToCLOpenCLKernel::SetConstArgs() { return RET_OK; }

void GLToCLOpenCLKernel::SetGlobalLocal() {
  global_size_ = {N_ * H_, W_ * UP_DIV(C_, C4NUM)};
  local_size_ = {1, 1};
  std::cerr << "N_ : " << N_
            << "H_ : " << H_
            << "W_ : " << W_
            << "C_ : " << C_<< std::endl;
  std::cerr << "Global H : " << N_ * H_ << ", W : " << W_ * UP_DIV(C_, C4NUM) <<std::endl;
  std::cerr << "ocl_runtime_->DeviceMaxWorkGroupSize: " << ocl_runtime_->DeviceMaxWorkGroupSize();
  OpenCLKernel::AlignGlobalLocal(global_size_, local_size_);
}

int GLToCLOpenCLKernel::Prepare() {
  auto out_tensor = out_tensors_.front();
  auto in_tensor = in_tensors_.front();
  std::string kernel_name;
  if (out_mem_type_ == lite::opencl::MemType::IMG) {
    kernel_name = "GLTexture2D_to_IMG";
    auto output = GpuTensorInfo(out_tensor);
    N_ = output.N;
    H_ = output.H;
    W_ = output.W;
    C_ = output.C;
  } else {
    kernel_name = "IMG_to_GLTexture2D";
    auto input = GpuTensorInfo(in_tensor);
    N_ = input.N;
    H_ = input.H;
    W_ = input.W;
    C_ = input.C;
  }
  std::cerr << "kernel_name : " << kernel_name << std::endl;
  std::cerr << "N_ : " << N_
            << "H_ : " << H_
            << "W_ : " << W_
            << "C_ : " << C_<< std::endl;
            
  this->set_name(kernel_name);

  const std::string program_name = "GLTexture2D_to_img";
  std::string source = gl_to_cl_source;
  if (!ocl_runtime_->LoadSource(program_name, source)) {
    MS_LOG(ERROR) << "Load source failed.";
    return RET_ERROR;
  }
  auto ret = ocl_runtime_->BuildKernel(kernel_, program_name, kernel_name);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build kernel failed.";
    return ret;
  }


  SetGlobalLocal();
  if (SetConstArgs() != RET_OK) {
    MS_LOG(ERROR) << "SeConstArgs failed.";
    return RET_ERROR;
  }
  MS_LOG(DEBUG) << kernel_name << " Init Done!";
  return RET_OK;
}

int GLToCLOpenCLKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  MS_LOG(INFO) << "Create Opencl image from OpenGL texture";
  std::cout << this->name() << " Running!" << std::endl;
  std::cout << "Create Opencl image from OpenGL texture" << std::endl;
  cl::Context *context = ocl_runtime_->Context();
  auto dst_mem_type = out_mem_type_;
  if(dst_mem_type == lite::opencl::MemType::IMG){
    auto data_type = in_tensors_.front()->data_type();
    if (data_type != kNumberTypeGLUInt) {
      MS_LOG(WARNING) << "Unsupported data type " << data_type;
      return RET_ERROR;
    }
    auto in_tensor = in_tensors_.front();
    cl_GLuint *gl_texture_2d_ = reinterpret_cast<cl_GLuint *>(in_tensor->data());
    std::cout << "gl_texture_2d_:" << *gl_texture_2d_ << " || " << gl_texture_2d_ << std::endl;
    auto img_gl = cl::ImageGL(*context, CL_MEM_READ_ONLY, GL_TEXTURE_2D, 0, *gl_texture_2d_, this->err_);

    MS_LOG(ERROR) << "***************** img_gl = " << &img_gl << "************Creat ImageGl success : " << this->err_ << std::endl;
    //auto sampler = cl::Sampler(*context, CL_FALSE, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_LINEAR, NULL);

    if(kernel_.setArg(0, sizeof(cl_mem), &img_gl) != CL_SUCCESS){
      MS_LOG(ERROR) << "SetKernelArg failed.";
      return RET_ERROR;
    }
    MS_LOG(ERROR) << "*****************************Creat ImageGl success : " << this->err_ << std::endl;
    if (ocl_runtime_->SetKernelArg(kernel_, 1, out_tensors_.front()->data(), (dst_mem_type == lite::opencl::MemType::BUF)) != CL_SUCCESS) {
      MS_LOG(ERROR) << "SetKernelArg failed.";
      return RET_ERROR;
    }
    MS_LOG(ERROR) << "*****************************Creat ImageGl success : " << this->err_ << std::endl;
    if (ocl_runtime_->RunKernel(kernel_, global_range_, local_range_, nullptr, &event_) != RET_OK) {
      MS_LOG(ERROR) << "RunKernel failed.";
      return RET_ERROR;
    }

    cl::size_type row_pitch;
    cl::size_type slice_pitch;
    cl::array<cl::size_type, 3> origin_{0, 0, 0};
    cl::array<cl::size_type, 3> region_{224, 224, 1};
    MS_LOG(ERROR)  << "read img from cl mem success!";
    auto *deviceOutputData = reinterpret_cast<float *>(ocl_runtime_->GetDefaultCommandQueue()->enqueueMapImage(
      img_gl, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, origin_, region_, &row_pitch, &slice_pitch));
    MS_LOG(ERROR)  << "read img from cl mem success!";
    for (int i = 0; i < 224 * 224 *3; i++) {
      MS_LOG(ERROR)  << "print img i" << i;
      std::cerr << " " << deviceOutputData[i];
    }
    MS_LOG(ERROR)  << "print img from cl mem success!";
    std::cerr << std::endl;
  } else {
    auto out_tensor = out_tensors_.front();
    std::cout << "*****************************Creat ImageGl from out_tensor: " << std::endl;
    auto gl_texture_2d_ = reinterpret_cast<cl_GLuint *>(out_tensor->data());
    std::cout << "gl_texture_2d_:" << *gl_texture_2d_ << " || " << gl_texture_2d_ << std::endl;
    auto img_gl = cl::ImageGL(*context, CL_MEM_WRITE_ONLY, GL_TEXTURE_2D, 0, *gl_texture_2d_, this->err_);
    MS_LOG(ERROR) << "*****************************Creat ImageGl success : " << this->err_;
    MS_LOG(ERROR) << "***************** img_gl = " << &img_gl << "************Creat ImageGl success : " << this->err_;
    // auto sampler = cl::Sampler(*context, CL_FALSE, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_LINEAR, NULL);
    if (ocl_runtime_->SetKernelArg(kernel_, 0, in_tensors_.front()->data()) != CL_SUCCESS) {
      MS_LOG(ERROR) << "SetKernelArg failed.";
      return RET_ERROR;
    }
    if (kernel_.setArg(1, sizeof(cl_mem), &img_gl) != CL_SUCCESS) {
      MS_LOG(ERROR) << "SetKernelArg failed.";
      return RET_ERROR;
    }
    MS_LOG(ERROR) << "*****************************Creat ImageGl success : " << this->err_ << std::endl;
    if (ocl_runtime_->RunKernel(kernel_, global_range_, local_range_, nullptr, &event_) != RET_OK) {
      MS_LOG(ERROR) << "RunKernel failed.";
      return RET_ERROR;
    }

    std::cerr << "in_tensors_.front()->tensor_name() ：" << in_tensors_.front()->tensor_name() << std::endl;
    std::cerr << "*in_tensors_.front() ：" << (in_tensors_.front()) << std::endl;
    cl::size_type row_pitch;
    cl::size_type slice_pitch;
    cl::array<cl::size_type, 3> origin_{0, 0, 0};
    cl::array<cl::size_type, 3> region_{1, 251, 1};

    auto *deviceOutputData = reinterpret_cast<float *>(ocl_runtime_->GetDefaultCommandQueue()->enqueueMapImage(
      img_gl, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, origin_, region_, &row_pitch, &slice_pitch));
    for (int i = 0; i < 1001; i++) {
      std::cerr << " " << deviceOutputData[i];
    }
    std::cerr << std::endl;
  }

  MS_LOG(ERROR) << "*****************************Run ImageGl success" << this->err_ << std::endl;
  return RET_OK;
}

int GLToCLOpenCLKernel::InferShape() {
  if (!InferShapeDone()) {
    out_tensors_.front()->set_shape(in_tensors_.front()->shape());
  }
  return RET_OK;
}
}  // namespace mindspore::kernel