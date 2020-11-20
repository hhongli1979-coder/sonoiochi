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
#include "src/runtime/kernel/arm/int8/batch_to_space_int8.h"
#include "schema/model_generated.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_FORMAT_ERR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BatchToSpace;
using mindspore::schema::PrimitiveType_BatchToSpaceND;

namespace mindspore::kernel {
int BatchToSpaceInt8CPUKernel::Init() {
  auto in_quant = in_tensors_[0]->quant_params()[0];
  auto out_quant = out_tensors_[0]->quant_params()[0];

  quant_.in_quant_arg_.scale_ = in_quant.scale;
  quant_.in_quant_arg_.zp_ = in_quant.zeroPoint;

  quant_.out_quant_arg_.scale_ = out_quant.scale;
  quant_.out_quant_arg_.zp_ = out_quant.zeroPoint;

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int BatchToSpaceInt8CPUKernel::ReSize() {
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

int BatchToSpaceInt8HwRun(void *cdata, int task_id) {
  auto conv = reinterpret_cast<BatchToSpaceInt8CPUKernel *>(cdata);
  auto error_code = conv->DoRun(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "BatchToSpace Int8 Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchToSpaceInt8CPUKernel::DoRun(int task_id) {
  const bool no_quant = (quant_.in_quant_arg_.scale_ == quant_.out_quant_arg_.scale_ &&
                         quant_.in_quant_arg_.zp_ == quant_.out_quant_arg_.zp_);
  const bool no_crop = (param_->crops_[0] == 0 && param_->crops_[2] == 0);

  if (no_quant) {
    if (no_crop) {
      BatchToSpaceNoCrop(input_ptr_, output_ptr_, param_->in_shape_, param_->out_shape_[0], param_->block_shape_,
                         sizeof(int8_t), thread_count_, task_id);
    } else {
      BatchToSpaceWithCrop(input_ptr_, output_ptr_, param_->in_shape_, param_->out_shape_[0], param_->block_shape_,
                           param_->crops_, sizeof(int8_t), thread_count_, task_id);
    }
  } else {
    if (no_crop) {
      BatchToSpaceNoCropForNHWCInt8(input_ptr_, output_ptr_, param_->in_shape_, param_->out_shape_[0],
                                    param_->block_shape_, &quant_.in_quant_arg_, &quant_.out_quant_arg_);
    } else {
      BatchToSpaceForNHWCInt8(input_ptr_, output_ptr_, param_->in_shape_, param_->out_shape_[0], param_->block_shape_,
                              param_->crops_, &quant_.in_quant_arg_, &quant_.out_quant_arg_);
    }
  }
  return RET_OK;
}

int BatchToSpaceInt8CPUKernel::Run() {
  input_ptr_ = reinterpret_cast<int8_t *>(in_tensors_[0]->data_c());
  output_ptr_ = reinterpret_cast<int8_t *>(out_tensors_[0]->data_c());

  ParallelLaunch(this->context_->thread_pool_, BatchToSpaceInt8HwRun, this, thread_count_);
  return RET_OK;
}

kernel::LiteKernel *CpuBatchToSpaceInt8KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                                     const std::vector<lite::Tensor *> &outputs,
                                                     OpParameter *op_parameter, const lite::InnerContext *ctx,
                                                     const kernel::KernelKey &desc,
                                                     const mindspore::lite::PrimitiveC *primitive) {
  if (op_parameter == nullptr) {
    MS_LOG(ERROR) << "Input op_parameter is nullptr!";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) BatchToSpaceInt8CPUKernel(op_parameter, inputs, outputs, ctx, primitive);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new BatchToSpaceInt8CPUKernel fail!";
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
REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_BatchToSpace, CpuBatchToSpaceInt8KernelCreator)
REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_BatchToSpaceND, CpuBatchToSpaceInt8KernelCreator)
}  // namespace mindspore::kernel
