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

#include "coder/opcoders/nnacl/fp32/tile_fp32_coder.h"
#include <string>
#include <type_traits>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"

using mindspore::schema::PrimitiveType_TileFusion;

namespace mindspore::lite::micro::nnacl {
void TileFP32Coder::ComputeStrides(const int *shape, int *strides, int ndim) const {
  int stride = 1;
  for (int i = ndim - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= shape[i];
  }
}

int TileFP32Coder::TileDoubleInputScenes() {
  CHECK_NULL_RETURN(input_tensors_.at(SECOND_INPUT));
  auto multiple_tensor = input_tensors_.at(SECOND_INPUT);
  if (multiple_tensor->data() == nullptr) {
    return RET_OK;
  }
  if (multiple_tensor->ElementsNum() > static_cast<int>(input_tensor_->shape().size())) {
    MS_LOG(ERROR) << "tile's input1 data_num cannot be larger than input0's shape_size.";
    return RET_ERROR;
  }
  if (multiple_tensor->data_type() != kNumberTypeInt && multiple_tensor->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "multiple_tensor->data_type():" << multiple_tensor->data_type()
                  << " must be kNumberTypeInt32 or kNumberTypeInt!";
    return RET_ERROR;
  }
  for (int i = 0; i < multiple_tensor->ElementsNum(); ++i) {
    if (static_cast<int *>(multiple_tensor->data())[i] <= 0) {
      MS_LOG(ERROR) << "Tile input1 data must be greater than 0";
      return RET_ERROR;
    }
    tile_struct_.dims_[i] = i;
    tile_struct_.multiples_[i] = static_cast<int *>(multiple_tensor->data())[i];
  }
  return RET_OK;
}

int TileFP32Coder::TileFillOneDimTileParam() {
  // check if tile exact one dim
  int large_one_multiple_count = 0;
  int multiple = 0;
  int mul_index = 0;

  for (int i = 0; i < tile_struct_.in_dim_; ++i) {
    if (tile_struct_.multiples_[i] > 1) {
      large_one_multiple_count++;
      multiple = tile_struct_.multiples_[i];
      mul_index = i;
    }
  }
  tile_struct_.one_dim_tile_ = large_one_multiple_count == 1;
  if (tile_struct_.one_dim_tile_) {
    tile_struct_.fast_multiple_ = static_cast<size_t>(multiple);
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(tile_struct_.in_shape_[mul_index], tile_struct_.in_strides_[mul_index]),
                       RET_ERROR, "mul overflow");
    tile_struct_.fast_stride_ =
      static_cast<size_t>(tile_struct_.in_shape_[mul_index] * tile_struct_.in_strides_[mul_index]);
    MS_CHECK_TRUE_RET(tile_struct_.fast_stride_ >= 1, RET_ERROR);
    tile_struct_.fast_outer_size_ = static_cast<size_t>(input_tensor_->ElementsNum()) / tile_struct_.fast_stride_;
  }
  tile_struct_.resize_done_ = true;
  return RET_OK;
}

int TileFP32Coder::Prepare(CoderContext *const context) {
  tile_param_ = reinterpret_cast<TileParameter *>(parameter_);
  tile_struct_.dims_size_ = tile_param_->dims_size_;
  tile_struct_.data_size_ = DataTypeSize(input_tensor_->data_type());
  for (int i = 0; i < MAX_SHAPE_SIZE; i++) {
    tile_struct_.dims_[i] = tile_param_->dims_[i];
    tile_struct_.multiples_[i] = tile_param_->multiples_[i];
  }
  if (input_tensors_.size() == C2NUM) {
    int ret = TileDoubleInputScenes();
    MS_CHECK_TRUE_RET(ret == RET_OK, ret);
  }
  tile_struct_.in_dim_ = static_cast<int>(input_tensor_->shape().size());
  MS_CHECK_TRUE(tile_struct_.in_dim_ > 0 && tile_struct_.in_dim_ <= MAX_SHAPE_SIZE, "invalid dims count");
  MS_CHECK_FALSE_MSG(static_cast<int>(output_tensor_->shape().size()) < tile_struct_.in_dim_, RET_ERROR,
                     "invalid output shape number.");
  for (int i = 0; i < tile_struct_.in_dim_; ++i) {
    tile_struct_.in_shape_[i] = input_tensor_->shape().at(i);
    tile_struct_.out_shape_[i] = output_tensor_->shape().at(i);
  }
  ComputeStrides(tile_struct_.in_shape_, tile_struct_.in_strides_, tile_struct_.in_dim_);
  ComputeStrides(tile_struct_.out_shape_, tile_struct_.out_strides_, tile_struct_.in_dim_);

  for (size_t i = 0; i < tile_struct_.dims_size_; i++) {
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(tile_struct_.multiples_[i], tile_struct_.in_shape_[i]), RET_ERROR,
                       "mul overflow");
    int ele_num = tile_struct_.multiples_[i] * tile_struct_.in_shape_[i] - 1;
    MS_CHECK_FALSE_MSG(INT_MUL_OVERFLOW(tile_struct_.out_strides_[i], ele_num), RET_ERROR, "mul overflow");
  }
  int ret = TileFillOneDimTileParam();
  MS_CHECK_TRUE_RET(ret == RET_OK, ret);
  return RET_OK;
}

int TileFP32Coder::DoCode(CoderContext *const context) {
  // generate code .h .c
  Collect(context,
          {
            "nnacl/base/tile_base.h",
          },
          {
            "tile_base.c",
          });

  NNaclFp32Serializer code;

  tile_struct_.input_addr_ = static_cast<uint8_t *>(input_tensor_->data());
  tile_struct_.output_addr_ = static_cast<uint8_t *>(output_tensor_->data());
  code.CodeStruct("tile_struct", tile_struct_);
  // call the op function
  code.CodeFunction("Tile", input_tensor_, output_tensor_, "&tile_struct");
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_TileFusion, CPUOpCoderCreator<TileFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
