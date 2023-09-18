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

#include "coder/opcoders/nnacl/fp32/transpose_fp32_coder.h"
#include <vector>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"

using mindspore::schema::PrimitiveType_Transpose;
namespace mindspore::lite::micro::nnacl {
namespace {
const std::vector<int> kPermOpt = {0, 2, 1};
}  // namespace

int TransposeFp32Coder::Prepare(CoderContext *const context) {
  param_ = reinterpret_cast<TransposeParameter *>(parameter_);
  MS_CHECK_PTR(param_);
  if (input_tensors_[SECOND_INPUT]->data_type() != kNumberTypeInt32 ||
      input_tensors_[SECOND_INPUT]->data_type() != kNumberTypeInt) {
    MS_LOG(INFO) << "Transpose second input's data type must be int32";
    return RET_PARAM_INVALID;
  }
  return RET_OK;
}

int TransposeFp32Coder::ReSize(CoderContext *const context) {
  // if dynamic shape scene, opcoder need to do infer shape first
  if (dynamic_mem_manager_ != nullptr) {
    auto ret = DoInferShape();
    MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Transpose do infer shape failed!");
  }
  param_->num_axes_ = 0;
  if (input_tensors_.size() == C2NUM) {
    param_->num_axes_ = input_tensors_[SECOND_INPUT]->ElementsNum();
    param_->perm_size_ = input_tensors_[SECOND_INPUT]->shape()[0];
  }
  if (input_tensors_.at(kInputIndex)->shape().size() > MAX_TRANSPOSE_DIM_SIZE) {
    return RET_OUT_OF_TENSOR_RANGE;
  }
  // get perm data
  auto ret = ResetStatus();
  MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Do transpose reset failed.");
  is_valid_ = input_tensor_->shape().size() == param_->num_axes_ && input_tensor_->shape().size() == param_->perm_size_;
  if (!is_valid_) {
    return RET_OK;
  }
  ret = OptimizeShape();
  MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Do transpose shape-opt failed.");
  is_valid_ = perm_.size() > C1NUM;
  if (!is_valid_) {
    return RET_OK;
  }
  ret = ComputeOfflineInfo();
  MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Do compute transpose offline info failed.");
  return RET_OK;
}

int TransposeFp32Coder::ResetStatus() {
  int trans_nd[MAX_TRANSPOSE_DIM_SIZE] = {0, 2, 1};
  int *perm_data{nullptr};
  if (input_tensor_->shape().size() != static_cast<size_t>(param_->num_axes_)) {
    perm_data = trans_nd;
    if (input_tensor_->shape().size() == Num3 && param_->num_axes_ == Num4) {
      param_->num_axes_ = Num3;
    }
    if (param_->num_axes_ == 0) {
      for (size_t i = 0; i < input_tensor_->shape().size(); ++i) {
        trans_nd[i] = static_cast<int>(input_tensor_->shape().size()) - 1 - static_cast<int>(i);
      }
      param_->num_axes_ = static_cast<int>(input_tensor_->shape().size());
    }
  } else {
    MS_CHECK_TRUE_RET(input_tensors_.size() == DIMENSION_2D, RET_ERROR);
    auto perm_tensor = input_tensors_.at(1);
    perm_data = reinterpret_cast<int *>(perm_tensor->data());
    MSLITE_CHECK_PTR(perm_data);
    std::vector<int> perm(perm_data, perm_data + input_tensors_[SECOND_INPUT]->ElementsNum());
    if (perm.size() != std::unordered_set<int>(perm.cbegin(), perm.cend()).size()) {
      MS_LOG(ERROR) << "Invalid perm, the same element exits in perm.";
      return RET_ERROR;
    }
  }
  NNACL_CHECK_TRUE_RET(param_->num_axes_ <= MAX_TRANSPOSE_DIM_SIZE, RET_PARAM_INVALID);
  for (int i = 0; i < param_->num_axes_; ++i) {
    param_->perm_[i] = perm_data[i];
  }
  return RET_OK;
}

int TransposeFp32Coder::OptimizeShape() {
  auto in_shape = input_tensor_->shape();
  for (int i = 0; i < param_->num_axes_; i++) {
    if (param_->perm_[i] < 0 || param_->perm_[i] >= param_->num_axes_) {
      MS_LOG(ERROR) << "Check perm failed.";
      return RET_ERROR;
    }
  }
  // first step, delete dimension where value is 1.
  std::vector<int> in_shape_temp;
  std::vector<int> perm_diff(in_shape.size(), 0);
  for (size_t i = 0; i < in_shape.size(); ++i) {
    if (in_shape[i] != 1) {
      in_shape_temp.push_back(in_shape[i]);
      continue;
    }
    for (size_t j = 0; j < in_shape.size(); ++j) {
      if (param_->perm_[j] < static_cast<int>(i)) {
        continue;
      }
      if (param_->perm_[j] == static_cast<int>(i)) {
        perm_diff[j] = static_cast<int>(i) + 1;
      } else {
        perm_diff[j] += 1;
      }
    }
  }
  std::vector<int> perm_temp;
  for (size_t i = 0; i < in_shape.size(); ++i) {
    int diff = param_->perm_[i] - perm_diff[i];
    if (diff < 0) {
      continue;
    }
    perm_temp.push_back(diff);
  }
  MS_CHECK_TRUE_MSG(in_shape_temp.size() == perm_temp.size(), RET_ERROR, "Do transpose delete dimension failed.");

  // second step, fuse continuous dimension.
  size_t axis_num = in_shape_temp.size();
  std::vector<std::vector<int>> segments;
  for (size_t i = 0; i < axis_num;) {
    std::vector<int> segment{perm_temp[i]};
    ++i;
    for (; i < axis_num; ++i) {
      if (perm_temp[i] - 1 != perm_temp[i - 1]) {
        break;
      }
      segment.push_back(perm_temp[i]);
    }
    segments.push_back(segment);
  }
  in_shape_ = std::vector<int>(segments.size(), 1);
  perm_ = std::vector<int>(segments.size(), 0);
  for (size_t i = 0; i < segments.size(); ++i) {
    for (size_t j = 0; j < segments.size(); ++j) {
      perm_[i] += (segments[j].front() < segments[i].front() ? 1 : 0);
    }
    for (auto index : segments[i]) {
      MS_CHECK_FALSE(INT_MUL_OVERFLOW(in_shape_[perm_[i]], in_shape_temp[index]), RET_ERROR);
      in_shape_[perm_[i]] *= in_shape_temp[index];
    }
  }
  return RET_OK;
}

int TransposeFp32Coder::ComputeOfflineInfo() {
  param_->num_axes_ = static_cast<int>(in_shape_.size());
  MS_CHECK_TRUE_MSG(param_->num_axes_ >= C3NUM, RET_ERROR, "The func can run only under axis-num >= 3.");
  for (int i = 0; i < param_->num_axes_; ++i) {
    param_->perm_[i] = perm_[i];
    out_shape_[i] = in_shape_[perm_[i]];
  }
  param_->strides_[param_->num_axes_ - 1] = 1;
  param_->out_strides_[param_->num_axes_ - 1] = 1;
  param_->data_num_ = static_cast<int>(input_tensor_->ElementsNum());
  for (int i = param_->num_axes_ - 2; i >= 0; i--) {
    param_->strides_[i] = in_shape_[i + 1] * param_->strides_[i + 1];
    param_->out_strides_[i] = out_shape_[i + 1] * param_->out_strides_[i + 1];
  }
  return RET_OK;
}

void TransposeFp32Coder::GetNHNCTransposeFunc() {
  auto out_shape = output_tensor_->shape();
  if (input_tensor_->shape().size() == DIMENSION_4D && param_->perm_[0] == 0 && param_->perm_[1] == kTwo &&
      param_->perm_[kTwo] == kThree && param_->perm_[kThree] == 1) {
    nhnc_param_[0] = out_shape[0];
    nhnc_param_[1] = out_shape[1] * out_shape[kTwo];
    nhnc_param_[kTwo] = out_shape[kThree];
    if (input_tensor_->data_type() == kNumberTypeFloat32) {
      NHNCTransposeFunc_ = "PackNCHWToNHWCFp32";
    }
  }
  if (input_tensor_->shape().size() == DIMENSION_4D && param_->perm_[0] == 0 && param_->perm_[1] == kThree &&
      param_->perm_[kTwo] == 1 && param_->perm_[kThree] == kTwo) {
    nhnc_param_[0] = out_shape[0];
    nhnc_param_[1] = out_shape[kTwo] * out_shape[kThree];
    nhnc_param_[kTwo] = out_shape[1];
    if (input_tensor_->data_type() == kNumberTypeFloat32) {
      NHNCTransposeFunc_ = "PackNHWCToNCHWFp32";
    }
  }
}

int TransposeFp32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "wrapper/fp32/transpose_fp32_wrapper.h",
            "nnacl/transpose_parameter.h",
            "nnacl/errorcode.h",
            "nnacl/fp32/transpose_fp32.h",
          },
          {
            "transpose_fp32_wrapper.c",
            "transpose_fp32.c",
          });

  NNaclFp32Serializer code;
  if (input_tensor_->shape().size() != static_cast<size_t>(param_->num_axes_)) {
    code.CodeFunction("memcpy", output_tensor_, input_tensor_, input_tensor_->Size());
    context->AppendCode(code.str());
    return RET_OK;
  }
  if (input_tensors_.size() == DIMENSION_2D) {
    auto input_perm = input_tensors_.at(1);
    MS_CHECK_TRUE_RET(input_perm != nullptr, RET_ERROR);
    MS_CHECK_TRUE_RET(input_perm->data() != nullptr, RET_ERROR);
    int *perm_data = reinterpret_cast<int *>(input_perm->data());
    for (int i = 0; i < input_perm->ElementsNum(); ++i) {
      param_->perm_[i] = perm_data[i];
    }
    for (int i = input_perm->ElementsNum(); i < MAX_SHAPE_SIZE; ++i) {
      param_->perm_[i] = 0;
    }
  }
  GetNHNCTransposeFunc();
  if (!NHNCTransposeFunc_.empty()) {
    if (!support_parallel_) {
      code.CodeFunction(NHNCTransposeFunc_, input_tensor_, output_tensor_, nhnc_param_[0], nhnc_param_[1],
                        nhnc_param_[kTwo], kDefaultTaskId, 1);
    } else {
      code.CodeStruct("transpose_param", *param_);
      code.CodeBaseStruct("TransposeFp32Args", kRunArgs, input_tensor_, output_tensor_, nhnc_param_[0], nhnc_param_[1],
                          nhnc_param_[kTwo], "&transpose_param");
      if (NHNCTransposeFunc_ == "PackNCHWToNHWCFp32") {
        code.CodeFunction(kParallelLaunch, "DoTransposeNCHWToNHWC", kRunArgsAddr,
                          "transpose_param.op_parameter_.thread_num_");
      } else if (NHNCTransposeFunc_ == "PackNHWCToNCHWFp32") {
        code.CodeFunction(kParallelLaunch, "DoTransposeNHWCToNCHW", kRunArgsAddr,
                          "transpose_param.op_parameter_.thread_num_");
      }
    }
    context->AppendCode(code.str());
    return RET_OK;
  }

  code.CodeStruct("trans_param", *param_);
  auto out_shape = output_tensor_->shape();
  dims_ = static_cast<int>(out_shape.size());
  code.CodeArray("output_shape", out_shape.data(), dims_, true);
  if (dims_ > MAX_TRANSPOSE_DIM_SIZE) {
    int *dim_size = reinterpret_cast<int *>(malloc(dims_ * sizeof(int)));
    if (dim_size == nullptr) {
      return RET_NULL_PTR;
    }
    *(dim_size + dims_ - 1) = 1;
    for (int i = dims_ - 1; i > 0; --i) {
      *(dim_size + i - 1) = *(dim_size + i) * out_shape[i];
    }
    code.CodeArray("dim_size", dim_size, dims_);
    int *position = reinterpret_cast<int *>(malloc(dims_ * thread_num_ * sizeof(int)));
    if (position == nullptr) {
      free(dim_size);
      return RET_NULL_PTR;
    }
    code.CodeArray("position", position, dims_ * thread_num_);
    code.CodeFunction("TransposeDimsFp32", input_tensor_, output_tensor_, "output_shape", "trans_param.perm_",
                      "trans_param.strides_", "trans_param.out_strides_", "trans_param.num_axes_", kDefaultTaskId,
                      thread_num_);
    free(dim_size);
    free(position);
  } else {
    code.CodeFunction("DoTransposeFp32", input_tensor_, output_tensor_, "output_shape", "trans_param.perm_",
                      "trans_param.strides_", "trans_param.out_strides_", "trans_param.data_num_",
                      "trans_param.num_axes_");
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Transpose, CPUOpCoderCreator<TransposeFp32Coder>)
}  // namespace mindspore::lite::micro::nnacl
