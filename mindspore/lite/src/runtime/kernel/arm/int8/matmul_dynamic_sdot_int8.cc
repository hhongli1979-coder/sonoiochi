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

#include "src/runtime/kernel/arm/int8/matmul_dynamic_sdot_int8.h"
#include "src/runtime/kernel/arm/int8/opt_op_handler.h"
#include "src/common/file_utils.h"
#include "nnacl/assembly/opt/assembly.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_MEMORY_FAILED;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
namespace {
int Arm64SdotPreRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  CHECK_NULL_RETURN(cdata);
  auto op = reinterpret_cast<MatMulDynamicSdotInt8Kernel *>(cdata);
  auto ret = op->MatMulDynamicArm64SdotPre(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "MatmulInt8Run error task_id[" << task_id << "] error_code[" << ret << "]";
    return ret;
  }
  return RET_OK;
}

int Arm64SdotRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  CHECK_NULL_RETURN(cdata);
  auto op = reinterpret_cast<MatMulDynamicSdotInt8Kernel *>(cdata);
  auto ret = op->MatMulDynamicArm64SdotImpl(task_id);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "MatmulInt8Run error task_id[" << task_id << "] error_code[" << ret << "]";
    return ret;
  }
  return RET_OK;
}
}  // namespace

int MatMulDynamicSdotInt8Kernel::MatMulDynamicArm64SdotPre(int task_id) {
  int row_thread_count = MSMIN(op_parameter_->thread_num_, UP_DIV(param_->row_align_, row_tile_));
  int row_stride = UP_DIV(UP_DIV(param_->row_align_, row_tile_), row_thread_count) * row_tile_;

  int row_current_stride = task_id * row_stride;
  int row_res_stride = param_->row_ - row_current_stride;
  int cur_r = MSMIN(row_res_stride, row_stride);
  if (cur_r <= 0) {
    return RET_OK;
  }

  auto current_a_pack = pack_a_ptr_ + row_current_stride * param_->deep_align_;
  if (param_->a_transpose_) {
    auto current_src_a = batch_input_ptr_ + row_current_stride;
    PackInput2Col4x4(current_src_a, current_a_pack, param_->deep_, cur_r, param_->row_);
  } else {
    auto current_src_a = batch_input_ptr_ + row_current_stride * param_->deep_;
    PackInput4x4(current_src_a, current_a_pack, param_->deep_, cur_r);
  }
  return RET_OK;
}

int MatMulDynamicSdotInt8Kernel::MatMulDynamicArm64SdotImpl(int task_id) {
  // Multi-thread split by col.
  int stride = thread_stride_ * col_tile_;
  int cur_stride = task_id * stride;
  int res_stride = param_->col_ - cur_stride;
  int cur_oc = MSMIN(stride, res_stride);
  if (cur_oc <= 0) {
    return RET_OK;
  }
  if (!param_->b_const_) {
    auto current_b_pack = batch_b_ptr_ + cur_stride * param_->deep_align_;
    if (param_->b_transpose_) {
      auto current_weight = batch_weight_ptr_ + cur_stride * param_->deep_;
      RowMajor2Row4x16MajorInt8(current_weight, current_b_pack, cur_oc, param_->deep_);
    } else {
      auto current_weight = batch_weight_ptr_ + cur_stride;
      RowMajor2Col4x16MajorPartInt8(current_weight, current_b_pack, param_->deep_, param_->col_, cur_oc);
    }
  }

  float *bias_ptr = fp32_bias_ptr_;
  if (fp32_bias_ptr_ != nullptr) {
    bias_ptr += cur_stride;
  }
  float *filter_scale = quant_param_->filter_scale_;
  if (filter_per_channel_) {
    filter_scale += cur_stride;
  }
  int c16div = cur_oc / C16NUM;
  int r4div = param_->row_ / C4NUM;
  for (int r = 0; r < r4div; ++r) {
    auto a_ptr = pack_a_ptr_ + r * param_->deep_align_ * C4NUM;
    for (int c = 0; c < c16div; ++c) {
      auto b_ptr = (batch_b_ptr_ + cur_stride * param_->deep_align_) + c * param_->deep_align_ * C16NUM;
      MatMulAssembly(a_ptr, b_ptr + cur_stride * param_->deep_align_,
                     batch_c_ptr_ + cur_stride + r * c * C4NUM * C16NUM, param_->deep_4_, filter_scale,
                     bias_ptr);
    }
  }
  //  DynamicMatmul4x16AIWI(pack_a_ptr_, batch_b_ptr_ + cur_stride * param_->deep_align_, bias_ptr,
  //                        batch_c_ptr_ + cur_stride, param_->row_, cur_oc, param_->deep_align_, param_->col_,
  //                        quant_param_->input_scale_, filter_scale, filter_per_channel_);
  //  for (int i = 0; i < 16; ++i) {
  //    std::cout << bias_ptr[i] << ",";
  //  }
  //  std::cout << std::endl;
  //    lite::WriteToBin("/home/yeyunpeng/PycharmProjects/tf_model/output/a_pakc",pack_a_ptr_,16);
  //    lite::WriteToBin("/home/yeyunpeng/PycharmProjects/tf_model/output/b_pack",pack_b_ptr_,64);
  //    lite::WriteToBin("/home/yeyunpeng/PycharmProjects/tf_model/output/a", in_tensors_.at(0)->data(), 16);
  //    lite::WriteToBin("/home/yeyunpeng/PycharmProjects/tf_model/output/b", in_tensors_.at(1)->data(), 64);
  return RET_OK;
}

void MatMulDynamicSdotInt8Kernel::InitParameter() {
  param_->a_const_ = (in_tensors_[0]->data() != nullptr);
  param_->b_const_ = (in_tensors_[1]->data() != nullptr);

  row_tile_ = C4NUM;
  col_tile_ = C16NUM;
  deep_tile_ = C4NUM;

  if (param_->b_transpose_) {
    b_pack_func_ = RowMajor2Row4x16MajorInt8;
  } else {
    b_pack_func_ = RowMajor2Col4x16MajorInt8;
  }
  return;
}

int MatMulDynamicSdotInt8Kernel::MatMulDynamicRunArm64Sdot() {
  int8_t *a_ptr = reinterpret_cast<int8_t *>(in_tensors_.at(0)->data());
  int8_t *b_ptr = reinterpret_cast<int8_t *>(in_tensors_.at(1)->data());
  float *c_ptr = reinterpret_cast<float *>(out_tensors_.at(0)->data());
  CHECK_NULL_RETURN(a_ptr);
  CHECK_NULL_RETURN(b_ptr);
  CHECK_NULL_RETURN(c_ptr);

  for (int i = 0; i < param_->batch; i++) {
    batch_input_ptr_ = a_ptr + i * param_->row_ * param_->deep_;
    auto ret = ParallelLaunch(this->ms_context_, Arm64SdotPreRun, this, op_parameter_->thread_num_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Arm64SdotPreRun error: [" << ret << "]";
      return ret;
    }

    batch_weight_ptr_ = b_ptr + i * param_->col_ * param_->deep_;
    batch_b_ptr_ = pack_b_ptr_ + i * param_->col_align_ * param_->deep_align_;
    batch_c_ptr_ = c_ptr + i * param_->row_ * param_->col_;

    ret = ParallelLaunch(this->ms_context_, Arm64SdotRun, this, thread_count_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Arm64SdotRun error: [" << ret << "]";
      return ret;
    }
  }
  return RET_OK;
}

int MatMulDynamicSdotInt8Kernel::Run() {
  auto ret = InitInputQuantParam();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init input quant param failed.";
    return ret;
  }
  if (!param_->b_const_) {
    ret = InitFilterQuantParam();
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Init filter quant param failed.";
      FreeQuantParam();
      return ret;
    }
  }
  return MatMulDynamicRunArm64Sdot();
}
}  // namespace mindspore::kernel
