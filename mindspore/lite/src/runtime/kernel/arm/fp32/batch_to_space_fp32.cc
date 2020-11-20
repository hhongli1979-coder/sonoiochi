/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "src/runtime/kernel/arm/fp32/batch_to_space_fp32.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BatchToSpace;
using mindspore::schema::PrimitiveType_BatchToSpaceND;

namespace mindspore::kernel {
int BatchToSpaceCPUKernel::Init() {
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int BatchToSpaceCPUKernel::ReSize() {
  auto in_shape = in_tensors_.at(0)->shape();
  auto out_shape = out_tensors_.at(0)->shape();

  memcpy(param_->in_shape_, in_shape.data(), 4 * sizeof(int));
  memcpy(param_->out_shape_, out_shape.data(), 4 * sizeof(int));

  ComputeStrides(param_->in_shape_, param_->in_stride_, 4);
  ComputeStrides(param_->out_shape_, param_->out_stride_, 4);

  param_->no_crop_ = true;
  for (int i = 0; i < 4; i++) {
    if (param_->crops_[i] != 0) {
      param_->no_crop_ = false;
      break;
    }
  }
  return RET_OK;
}

int BatchToSpaceRun(void *cdata, int task_id) {
  auto kernel = reinterpret_cast<BatchToSpaceCPUKernel *>(cdata);
  auto ret = kernel->DoRun(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "BatchToSpaceRun error task_id[" << task_id << "] error_code[" << ret << "]";
  }
  return ret;
}

int BatchToSpaceCPUKernel::DoRun(int task_id) {
  if (param_->no_crop_) {
    BatchToSpaceNoCrop(input_ptr_, output_ptr_, param_->in_shape_, param_->out_shape_[0], param_->block_shape_,
                       sizeof(float), thread_count_, task_id);
  } else {
    BatchToSpaceWithCrop(input_ptr_, output_ptr_, param_->in_shape_, param_->out_shape_[0], param_->block_shape_,
                         param_->crops_, sizeof(float), thread_count_, task_id);
  }
  return RET_OK;
}

int BatchToSpaceCPUKernel::Run() {
  input_ptr_ = reinterpret_cast<float *>(in_tensors_[0]->data_c());
  output_ptr_ = reinterpret_cast<float *>(out_tensors_[0]->data_c());
  ParallelLaunch(this->context_->thread_pool_, BatchToSpaceRun, this, thread_count_);
  return RET_OK;
}

kernel::LiteKernel *BatchToSpaceFp32KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                                  const std::vector<lite::Tensor *> &outputs, OpParameter *op_parameter,
                                                  const lite::InnerContext *ctx, const kernel::KernelKey &desc,
                                                  const mindspore::lite::PrimitiveC *primitive) {
  if (op_parameter == nullptr) {
    MS_LOG(ERROR) << "Input op_parameter is nullptr!";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) BatchToSpaceCPUKernel(op_parameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new BatchToSpaceCPUKernel fail!";
    free(op_parameter);
    return nullptr;
  }

  auto ret = kernel->Init();
  if (ret != RET_OK) {
    delete kernel;
    MS_LOG(ERROR) << "Init kernel failed, name: " << op_parameter->name_ << ", type: "
                  << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(op_parameter->type_));
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_BatchToSpace, BatchToSpaceFp32KernelCreator)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_BatchToSpaceND, BatchToSpaceFp32KernelCreator)
}  // namespace mindspore::kernel
