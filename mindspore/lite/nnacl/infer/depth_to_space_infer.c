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

#include "nnacl/infer/depth_to_space_infer.h"

int kDepthToSpaceOutputNum = 1;
int kDepthToSpaceInputNum = 1;
int DepthToSpaceInferShape(const TensorC **inputs, size_t inputs_size, TensorC **outputs, size_t outputs_size, OpParameter *parameter) {
  //MS_ASSERT(this->primitive_ != nullptr);
  if (parameter == NULL) return NNACL_NULL_PTR;
  if (outputs_size != kDepthToSpaceOutputNum || inputs_size != kDepthToSpaceInputNum) {
    //MS_LOG(ERROR) << "Invalid output/input size! output size: " << outputs.size() << ",input size: " << inputs.size();
    //return RET_PARAM_INVALID;
    return NNACL_PARAM_INVALID;
  }

  //auto input = inputs.at(0);
  const TensorC *input = inputs[0];
  if (input->format_ != Format_NHWC) {
    //MS_LOG(ERROR) << "depth_to_space only support NHWC now!";
    //return RET_FORMAT_ERR;
    return NNACL_FORMAT_ERR;
  }
  //outputs[0]->set_data_type(input->data_type());
  //outputs[0]->set_format(input->format());
  SetDataTypeFormat(input, outputs[0]);
  DepthToSpaceParameter *param = (DepthToSpaceParameter *) parameter;
  if (!param->op_parameter_.infer_flag_) {
    //return RET_OK;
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

  //int32_t block_size = GetBlockSize();
  int32_t block_size = param->block_size_;
  if (input_shape[kNHWC_C] % (block_size * block_size) != 0 || input_shape[kNHWC_C] == 0) {
    //MS_LOG(ERROR) << "input dimension c size " << input_shape[NHWC_C] << " should be mulitple of block_size("
    //              << block_size << ") * block_size)!";
    //return RET_PARAM_INVALID;
    return NNACL_PARAM_INVALID;
  }
  //std::vector<int32_t> output_shape(input_shape.size());
  int32_t output_shape[MAX_SHAPE_SIZE];
  size_t output_shape_size = input_shape_size;
  output_shape[kNHWC_N] = input_shape[kNHWC_N];
  output_shape[kNHWC_H] = input_shape[kNHWC_H] * block_size;
  output_shape[kNHWC_W] = input_shape[kNHWC_W] * block_size;
  output_shape[kNHWC_C] = input_shape[kNHWC_C] / (block_size * block_size);
  //outputs[0]->set_shape(output_shape);
  SetShapeArray(outputs[0], output_shape, output_shape_size);
  return NNACL_OK;
}