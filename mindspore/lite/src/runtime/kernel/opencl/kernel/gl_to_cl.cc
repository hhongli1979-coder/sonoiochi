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

int GLToCLOpenCLKernel::SetConstArgs() { return RET_OK; }

void GLToCLOpenCLKernel::SetGlobalLocal() {}

int GLToCLOpenCLKernel::Prepare() { return RET_OK; }

int GLToCLOpenCLKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  MS_LOG(INFO) << "Create Opencl image from OpenGL texture";
  std::cout << this->name() << " Running!" << std::endl;
  std::cout << "Create Opencl image from OpenGL texture" << std::endl;
  cl::Context *context = ocl_runtime_->Context();
  for(auto i = 0;i < in_tensors_.size();i++){
    auto in_tensor = in_tensors_[i];
    auto out_tensor = out_tensors_[i];
    cl_GLuint *gl_texture_2d_ = reinterpret_cast<cl_GLuint *>(in_tensor->data());
    std::cout << "gl_texture_2d_:" << *gl_texture_2d_ << " || " << gl_texture_2d_ << std::endl;
    auto cl_img = cl::ImageGL(*context, this->flags_, this->target_, this->mip_level_, *gl_texture_2d_, this->err_);
    out_tensor->set_data(&cl_img);
  }

  return RET_OK;
}

int GLToCLOpenCLKernel::InferShape() {
  return RET_OK;
}
}  // namespace mindspore::kernel