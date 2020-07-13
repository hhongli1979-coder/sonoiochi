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

#include "src/backend/arm/fp32/tile.h"
#include "src/kernel_registry.h"

using mindspore::lite::KernelRegistrar;
using mindspore::schema::PrimitiveType_Tile;

namespace mindspore::kernel {
int TileCPUKernel::Init() {
  for (int i = 0; i < tile_parameter_->in_dim_; ++i) {
    tile_parameter_->in_shape_[i] = inputs_[0]->shape()[i];
    tile_parameter_->out_shape_[i] = outputs_[0]->shape()[i];
  }
  ComputeStrides(tile_parameter_->in_shape_, tile_parameter_->in_strides_, tile_parameter_->in_dim_);
  ComputeStrides(tile_parameter_->out_shape_, tile_parameter_->out_strides_, tile_parameter_->in_dim_);
  return 0;
}

void TileCPUKernel::ComputeStrides(int *shape, int *strides, int ndim) {
  int stride = 1;
  for (int i = ndim - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= shape[i];
  }
}

int TileCPUKernel::InferShape() {
  if (tile_parameter_->in_dim_ != inputs_[0]->shape().size()) {
    MS_LOG(ERROR) << "dim is not equal between multiples and input.";
    return -1;
  }

  std::vector<int> out_shape;
  for (size_t i = 0; i < tile_parameter_->in_dim_; i++) {
    out_shape.push_back(inputs_.at(0)->shape()[i] * tile_parameter_->multiples_[i]);
  }
  outputs_[0]->set_shape(out_shape);
  outputs_[0]->set_data_type(kNumberTypeFloat32);
  return 0;
}

int TileCPUKernel::ReSize() { return 0; }

int TileCPUKernel::Run() {
  auto input_addr = reinterpret_cast<float *>(inputs_.at(0)->Data());
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  Tile(input_addr, output_addr, reinterpret_cast<TileParameter *>(opParameter));
  return 0;
}

kernel::LiteKernel *CpuTileFp32KernelCreator(const std::vector<tensor::Tensor *> &inputs,
                                     const std::vector<tensor::Tensor *> &outputs, OpParameter *parameter,
                                     const lite::Context *ctx, const KernelKey &desc) {
  MS_EXCEPTION_IF_NULL(parameter);
  MS_ASSERT(desc.type == PrimitiveType_Tile);
  auto *kernel = new (std::nothrow) TileCPUKernel(parameter, inputs, outputs);
  MS_EXCEPTION_IF_NULL(kernel);
  auto ret = kernel->InferShape();
  if (0 != ret) {
    MS_LOG(ERROR) << "InferShape kernel failed, name: " << parameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(parameter->type));
    return nullptr;
  }

  ret = kernel->Init();
  if (0 != ret) {
    MS_LOG(ERROR) << "Init kernel failed, name: " << parameter->name
                  << ", type: " << schema::EnumNamePrimitiveType(static_cast<schema::PrimitiveType>(parameter->type));
    return nullptr;
  }
  return kernel;
}

REG_OP(kCPU, PrimitiveType_Tile, CpuTileFp32KernelCreator)
}  // namespace mindspore::kernel
