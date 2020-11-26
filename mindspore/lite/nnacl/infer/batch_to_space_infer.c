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

#include "nnacl/infer/batch_to_space_infer.h"

const int kBatchToSpaceOutputNum = 1;
const int kBatchToSpaceInputNum = 1;
const int kBlockShapeSize = 2;
const int kCropsSize = 4;
int BatchToSpaceInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //MS_ASSERT(this->primitive_ != nullptr);
  if (parameter == NULL) return NNACL_NULL_PTR;
  if (outputs_size != kBatchToSpaceOutputNum || inputs_size != kBatchToSpaceInputNum) {
    //MS_LOG(ERROR) << "Invalid output/input size! output size: " << outputs.size() << ",input size: " << inputs.size();
    //return RET_PARAM_INVALID;
    return NNACL_PARAM_INVALID;
  }

  const TensorC *input = inputs[0];
  //if (input->format() != schema::Format::Format_NHWC) {
  if (input->format_ != Format_NHWC) {
    //MS_LOG(ERROR) << "batch_to_space only support NHWC now!";
    //return RET_FORMAT_ERR;
    return NNACL_FORMAT_ERR;
  }
  //outputs[0]->set_format(input->format());
  //outputs[0]->set_data_type(input->data_type());
  SetDataTypeFormat(input, outputs[0]);
  BatchToSpaceParameter *param = (BatchToSpaceParameter *)parameter;
  if (!param->op_parameter_.infer_flag_) {
    return NNACL_OK;
  }
  //auto input_shape = input->shape();
  int input_shape[MAX_SHAPE_SIZE];
  size_t input_shape_size = 0;
  ShapeSet(input->shape_, input->shape_size_, input_shape, &input_shape_size);
  //if (input_shape.size() != kDimension_4d) {
  if (input_shape_size != 4) {
    //MS_LOG(ERROR) << "input shape dimension size should == " << kDimension_4d;
    //return RET_PARAM_INVALID;
    return NNACL_PARAM_INVALID;
  }

  //auto block_shape = GetBlockShape();
  int *block_shape = param->block_shape_;
  //if (block_shape.size() != kBlockShapeSize) {
    //MS_LOG(ERROR) << "Block shape size should be " << kBlockShapeSize;
    //return RET_PARAM_INVALID;
  //  return NNACL_PARAM_INVALID;
  //}
  //auto crops = GetCrops();
  int *crops = param->crops_;
  //if (crops.size() != kCropsSize) {
    //MS_LOG(ERROR) << "Crops size should be " << kCropsSize;
    //return RET_PARAM_INVALID;
  //  return NNACL_PARAM_INVALID;
  //}
  int mul_block_shape = 1;

  for (size_t i = 0; i < kBlockShapeSize; ++i) {
    if (block_shape[i] <= 0) {
      //MS_LOG(ERROR) << "Input block_shape should > 0!";
      //return RET_PARAM_INVALID;
      return NNACL_PARAM_INVALID;
    }
    if (input_shape[kNHWC_N] % block_shape[i]) {
      //MS_LOG(ERROR) << "Dimension n " << input_shape[NHWC_N] << " can not divide block_shape[" << i << "] "
      //              << block_shape[i];
      return 1;
    }
    mul_block_shape *= block_shape[i];
  }

  if (input_shape[kNHWC_N] < mul_block_shape) {
    //MS_LOG(ERROR) << "Dimension n " << input_shape[NHWC_N] << " < product of block shape!";
    //return RET_PARAM_INVALID;
    return NNACL_PARAM_INVALID;
  }
  for (size_t i = 0; i < kCropsSize; ++i) {
    if (crops[i] < 0) {
      //MS_LOG(ERROR) << "Input crops should >= 0";
      //return RET_PARAM_INVALID;
      return NNACL_PARAM_INVALID;
    }
  }
  //std::vector<int32_t> output_shape(input_shape.size());
  int32_t output_shape[MAX_SHAPE_SIZE];
  size_t output_shape_size = input_shape_size;
  output_shape[kNHWC_N] = input_shape[kNHWC_N] / mul_block_shape;
  output_shape[kNHWC_H] = input_shape[kNHWC_H] * block_shape[0] - crops[0] - crops[1];
  output_shape[kNHWC_W] = input_shape[kNHWC_W] * block_shape[1] - crops[2] - crops[3];
  output_shape[kNHWC_C] = input_shape[kNHWC_C];

  //outputs[0]->set_shape(output_shape);
  SetShapeArray(outputs[0], output_shape, output_shape_size);
  //return RET_OK;
  return NNACL_OK;
}