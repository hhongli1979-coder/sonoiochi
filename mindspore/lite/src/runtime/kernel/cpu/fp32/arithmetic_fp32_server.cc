/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#if defined(SERVER_INFERENCE)

#include "src/runtime/kernel/cpu/fp32/arithmetic_fp32_server.h"
#include <set>
#include <vector>
#include "src/runtime/kernel_registry.h"
#include "nnacl/fp32/mul_fp32.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_AddFusion;
using mindspore::schema::PrimitiveType_DivFusion;
using mindspore::schema::PrimitiveType_Eltwise;
using mindspore::schema::PrimitiveType_FloorDiv;
using mindspore::schema::PrimitiveType_FloorMod;
using mindspore::schema::PrimitiveType_LogicalAnd;
using mindspore::schema::PrimitiveType_LogicalOr;
using mindspore::schema::PrimitiveType_Maximum;
using mindspore::schema::PrimitiveType_Minimum;
using mindspore::schema::PrimitiveType_Mod;
using mindspore::schema::PrimitiveType_MulFusion;
using mindspore::schema::PrimitiveType_RealDiv;
using mindspore::schema::PrimitiveType_SquaredDifference;
using mindspore::schema::PrimitiveType_SubFusion;

namespace mindspore::kernel {
namespace {
const std::set<int> kSupport2DCal = {PrimitiveType_MulFusion};
}

int ArithmeticCPUServerKernel::ChooseThreadCuttingStrategy() {
  block_boundary_infos_2d_.clear();
  if (kSupport2DCal.find(primitive_type_) == kSupport2DCal.end() || c_matric_.inner_size > C128NUM ||
      c_matric_.shape.size() <= C1NUM) {
    call_2d_ = false;
    return ArithmeticBaseCPUKernel::ChooseThreadCuttingStrategy();
  }
  call_2d_ = true;
  auto total_num = out_tensors_.front()->ElementsNum();
  if (UpdateThreadNumPass(TC_TYPE(primitive_type_, param_->activation_type_), 1, 1,
                          out_tensors_.at(0)->ElementsNum()) != RET_OK) {
    return RET_ERROR;
  }

  int64_t penultimate_dimension = c_matric_.shape[c_matric_.shape.size() - C2NUM];
  int64_t block_size = UP_DIV(total_num, thread_num_);
  int64_t split_point = 0;
  while (split_point < total_num) {
    int64_t start = split_point;
    int64_t end = start + block_size;
    if (end > total_num) {
      end = total_num;
    }
    BlockBoundaryInfo2D block_boundary_info_2d;
    block_boundary_info_2d.size_begin = start % c_matric_.inner_size;
    block_boundary_info_2d.size_end = end % c_matric_.inner_size;
    block_boundary_info_2d.inner_batch_begin = start / c_matric_.inner_size % penultimate_dimension;
    block_boundary_info_2d.inner_batch_end = end / c_matric_.inner_size % penultimate_dimension;
    block_boundary_info_2d.outer_batch_begin = start / c_matric_.inner_size / penultimate_dimension;
    block_boundary_info_2d.outer_batch_end = end / c_matric_.inner_size / penultimate_dimension;
    block_boundary_info_2d.a_unit[1] = a_matric_.inner_size;
    block_boundary_info_2d.b_unit[1] = b_matric_.inner_size;
    block_boundary_infos_2d_.push_back(block_boundary_info_2d);
    split_point = end;
  }
  thread_num_ = block_boundary_infos_2d_.size();
  return RET_OK;
}

void ArithmeticCPUServerKernel::ComputeOffset2D(int task_id) {
  auto penultimate_dimension_index = c_matric_.shape.size() - C2NUM;
  auto Compute = [this, penultimate_dimension_index, task_id](int64_t out_batch, int64_t row, int64_t col) {
    int64_t a_row = a_matric_.shape[penultimate_dimension_index] == 1 ? 0 : row;
    int64_t b_row = b_matric_.shape[penultimate_dimension_index] == 1 ? 0 : row;
    int64_t a_col = a_matric_.shape.back() == 1 ? 0 : col;
    int64_t b_col = b_matric_.shape.back() == 1 ? 0 : col;
    int64_t a_offset = (a_row * a_matric_.shape.back() + a_col);
    int64_t b_offset = (b_row * b_matric_.shape.back() + b_col);
    if (c_matric_.shape.size() == C2NUM) {
      block_boundary_infos_2d_[task_id].a_offset.push_back(a_offset * in_data_size_);
      block_boundary_infos_2d_[task_id].b_offset.push_back(b_offset * in_data_size_);
      return;
    }
    for (int i = static_cast<int>(c_matric_.shape.size()) - C3NUM; i >= 0; --i) {
      auto cur_dim = out_batch % c_matric_.shape[i];
      int64_t a_cur_dim = a_matric_.shape[i] == 1 ? 0 : cur_dim;
      int64_t b_cur_dim = b_matric_.shape[i] == 1 ? 0 : cur_dim;
      a_offset += (a_cur_dim * a_matric_.batch_post_sum[i]);
      b_offset += (b_cur_dim * b_matric_.batch_post_sum[i]);
      out_batch /= c_matric_.shape[i];
    }
    block_boundary_infos_2d_[task_id].a_offset.push_back(a_offset * in_data_size_);
    block_boundary_infos_2d_[task_id].b_offset.push_back(b_offset * in_data_size_);
  };
  int64_t outer_batch_begin = block_boundary_infos_2d_[task_id].outer_batch_begin;
  int64_t outer_batch_end = block_boundary_infos_2d_[task_id].outer_batch_end;
  int64_t inner_batch_begin = block_boundary_infos_2d_[task_id].inner_batch_begin;
  int64_t inner_batch_end = block_boundary_infos_2d_[task_id].inner_batch_end;
  int64_t size_begin = block_boundary_infos_2d_[task_id].size_begin;
  int64_t size_end = block_boundary_infos_2d_[task_id].size_end;
  Compute(outer_batch_begin, inner_batch_begin, size_begin);
  if (outer_batch_begin == outer_batch_end) {
    if (inner_batch_begin == inner_batch_end) {
      return;
    }
    if (size_begin != 0) {
      Compute(outer_batch_begin, inner_batch_begin + 1, 0);
    }
    if (size_end != 0) {
      Compute(outer_batch_begin, inner_batch_end, 0);
    }
    return;
  }
  if (size_begin != 0) {
    Compute(outer_batch_begin, inner_batch_begin + 1, 0);
  }
  ++outer_batch_begin;
  for (; outer_batch_begin < outer_batch_end; ++outer_batch_begin) {
    Compute(outer_batch_begin, 0, 0);
  }
  if (inner_batch_end == 0 && size_end == 0) {
    return;
  }
  Compute(outer_batch_end, 0, 0);
  if (size_end != 0) {
    Compute(outer_batch_end, inner_batch_end, 0);
  }
}

int ArithmeticCPUServerKernel::DoArithmetic(int task_id) {
  if (!call_2d_) {
    return ArithmeticBaseCPUKernel::DoArithmetic(task_id);
  }
  if (block_boundary_infos_2d_[task_id].a_offset.empty()) {
    ComputeOffset2D(task_id);
  }
  block_boundary_infos_2d_[task_id].offset_index = 0;
  auto penultimate_dimension = c_matric_.shape[c_matric_.shape.size() - C2NUM];
  int64_t outer_batch_begin = block_boundary_infos_2d_[task_id].outer_batch_begin;
  int64_t outer_batch_end = block_boundary_infos_2d_[task_id].outer_batch_end;
  int64_t inner_batch_begin = block_boundary_infos_2d_[task_id].inner_batch_begin;
  int64_t inner_batch_end = block_boundary_infos_2d_[task_id].inner_batch_end;
  int64_t size_begin = block_boundary_infos_2d_[task_id].size_begin;
  int64_t size_end = block_boundary_infos_2d_[task_id].size_end;
  auto unit_size = c_matric_.shape.back() * penultimate_dimension;
  block_boundary_infos_2d_[task_id].output =
    static_cast<uint8_t *>(c_matric_.data) +
    ((outer_batch_begin * unit_size + inner_batch_begin * c_matric_.inner_size + size_begin) * out_data_size_);
  if (outer_batch_begin == outer_batch_end) {
    return DoExecute2DUnit(inner_batch_begin, size_begin, inner_batch_end, size_end, task_id);
  }
  auto ret = DoExecute2DUnit(inner_batch_begin, size_begin, penultimate_dimension, 0, task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Do Arithmetic 2D-compute failed.";
    return RET_ERROR;
  }
  ++block_boundary_infos_2d_[task_id].offset_index;
  ++outer_batch_begin;
  for (; outer_batch_begin < outer_batch_end; ++outer_batch_begin) {
    ret = DoExecute2DUnit(0, 0, penultimate_dimension, 0, task_id);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Do Arithmetic 2D-compute failed.";
      return RET_ERROR;
    }
    ++block_boundary_infos_2d_[task_id].offset_index;
  }
  if (inner_batch_end == 0 && size_end == 0) {
    return RET_OK;
  }
  return DoExecute2DUnit(0, 0, inner_batch_end, size_end, task_id);
}

int ArithmeticCPUServerKernel::DoExecute2DUnit(int64_t row_start, int64_t col_start, int64_t row_end, int64_t col_end,
                                               int task_id) {
  auto &block_info = block_boundary_infos_2d_[task_id];
  const auto &a_offset = block_info.a_offset;
  const auto &b_offset = block_info.b_offset;
  int64_t offset = block_info.offset_index;
  auto output = block_info.output;
  auto a_ptr = static_cast<uint8_t *>(a_matric_.data) + a_offset[offset];
  auto b_ptr = static_cast<uint8_t *>(b_matric_.data) + b_offset[offset];
  if (row_start == row_end) {
    auto ret = DoExecute(a_ptr, b_ptr, output, col_end - col_start);
    block_info.output = output + (col_end - col_start) * out_data_size_;
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "failed to calculate.";
    }
    return ret;
  }
  if (col_start != 0) {
    int64_t size = c_matric_.inner_size - col_start;
    auto ret = DoExecute(a_ptr, b_ptr, output, size);
    output += (c_matric_.inner_size - col_start) * out_data_size_;
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "failed to calculate.";
      return RET_ERROR;
    }
    ++row_start;
    if (row_start == row_end && col_end == 0) {
      block_info.output = output;
      return RET_OK;
    }
    ++offset;
  }
  a_ptr = static_cast<uint8_t *>(a_matric_.data) + a_offset[offset];
  b_ptr = static_cast<uint8_t *>(b_matric_.data) + b_offset[offset];
  if (row_start == row_end) {
    auto ret = DoExecute(a_ptr, b_ptr, output, col_end);
    block_info.output = output + col_end * out_data_size_;
    block_info.offset_index = offset;
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "failed to calculate.";
    }
    return ret;
  }
  auto row_diff = row_end - row_start;
  auto penultimate_dimension_index = c_matric_.shape.size() - C2NUM;
  block_info.a_unit[0] = a_matric_.shape[penultimate_dimension_index] == 1 ? 1 : row_diff;
  block_info.b_unit[0] = b_matric_.shape[penultimate_dimension_index] == 1 ? 1 : row_diff;
  ElementMul2D(a_ptr, b_ptr, output, block_info.a_unit, block_info.b_unit, param_->activation_type_,
               in_tensors_[0]->data_type());
  output += (row_diff * c_matric_.inner_size) * out_data_size_;
  int ret = RET_OK;
  if (col_end != 0) {
    ++offset;
    a_ptr = static_cast<uint8_t *>(a_matric_.data) + a_offset[offset];
    b_ptr = static_cast<uint8_t *>(b_matric_.data) + b_offset[offset];
    ret = DoExecute(a_ptr, b_ptr, output, col_end);
    output += (col_end * out_data_size_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "failed to calculate.";
    }
  }
  block_info.output = output;
  block_info.offset_index = offset;
  return ret;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_MulFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_MulFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeBool, PrimitiveType_AddFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_AddFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_AddFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SubFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_SubFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_DivFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_RealDiv, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Mod, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_Mod, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_LogicalAnd, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeBool, PrimitiveType_LogicalAnd, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_LogicalAnd, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_LogicalOr, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeBool, PrimitiveType_LogicalOr, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Maximum, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Minimum, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_Maximum, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_Minimum, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_FloorDiv, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_FloorMod, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_FloorDiv, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_FloorMod, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SquaredDifference, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Eltwise, LiteKernelCreator<ArithmeticCPUServerKernel>)
REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_DivFusion, LiteKernelCreator<ArithmeticCPUServerKernel>)
}  // namespace mindspore::kernel
#endif
