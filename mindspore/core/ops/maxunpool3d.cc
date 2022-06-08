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

#include "ops/maxunpool3d.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MaxUnpool3DInferShape(const PrimitivePtr &primitive,
                                                    const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto in_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack())[kShape];
  auto indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShapeTrack())[kShape];
  auto data_format = GetValue<std::string>(primitive->GetAttr(kFormat));
  const int64_t x_rank = 5;
  (void)CheckAndConvertUtils::CheckInteger("input_rank", SizeToLong(in_shape.size()), kEqual, x_rank, op_name);
  for (int i = 0; i < x_rank; i++) {
    if (in_shape[i] <= 0) {
      MS_EXCEPTION(ValueError) << "For '" << op_name
                               << "', input shape must be greater than 0, but got: " << std::to_string(in_shape[i])
                               << ".";
    }
  }
  auto ksize = GetValue<std::vector<int64_t>>(primitive->GetAttr("ksize"));
  auto strides = GetValue<std::vector<int64_t>>(primitive->GetAttr("strides"));
  auto pads = GetValue<std::vector<int64_t>>(primitive->GetAttr("pads"));
  auto output_shape = GetValue<std::vector<int64_t>>(primitive->GetAttr("output_shape"));
  bool indices_flag = true;
  for (int i = 0; i < x_rank; i++){
    if(in_shape[i] != indices_shape[i]){
      indices_flag = false;
    }
  }

  if(indices_flag == false){
    if(x_rank == 4){
    MS_EXCEPTION(ValueError)<< "For '" << op_name 
                            << ", shape of input must match shape of indices, but got input shape " << "("
                            << std::to_string(in_shape[0]) << "," << std::to_string(in_shape[1]) << "," <<std::to_string(in_shape[2]) << "," <<std::to_string(in_shape[3])
                            << ")"
                            << ",indices shape " << "(" 
                            << std::to_string(indices_shape[0]) << "," << std::to_string(indices_shape[1]) << "," <<std::to_string(indices_shape[2]) << "," <<std::to_string(indices_shape[3])
                            << ")"
                            << ".";
    }
    if(x_rank == 5){
    MS_EXCEPTION(ValueError)<< "For '" << op_name 
                            << ", shape of input must match shape of indices, but got input shape " << "("
                            << std::to_string(in_shape[0]) << "," << std::to_string(in_shape[1]) << "," << std::to_string(in_shape[2]) << "," <<std::to_string(in_shape[3])<< "," <<std::to_string(in_shape[4])
                            << ")"
                            << ",indices shape " << "(" 
                            << std::to_string(indices_shape[0]) << "," << std::to_string(indices_shape[1]) << "," << std::to_string(indices_shape[2]) << "," <<std::to_string(indices_shape[3])<<"," <<std::to_string(indices_shape[4])
                            << ")"
                            << ".";
    }  
  }
  //获取到各个属性

  if (ksize[0] <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', the first element of parameter 'kernel_size' must be greater than 0, but got "
                             << std::to_string(ksize[0]) << ".";
  }
  if (ksize[1] <= 0 ) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the second element of 'kernel_size' must be greater than 0, but got: "
                             << std::to_string(ksize[1]) << ".";
  }
   if (ksize[2] <= 0 ) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the second element of 'kernel_size' must be greater than 0, but got: "
                             << std::to_string(ksize[2]) << ".";
  }
  if (strides[0] <= 0) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', the first element of parameter 'stride' must be greater than 0, but got "
                             << std::to_string(strides[0]) << ".";
  }
  if (strides[1] <= 0 ) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the second element of 'stride' must be greater than 0, but got: "
                             << std::to_string(strides[1]) << ".";
  }
  if (strides[2] <= 0 ) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the second element of 'stride' must be greater than 0, but got: "
                             << std::to_string(strides[2]) << ".";
 
  }
  if (pads[0] < 0) {
    MS_EXCEPTION(ValueError) << "For '" << op_name
                             << "', the first element of parameter 'padding' must be greater than 0, but got "
                             << std::to_string(pads[0]) << ".";
  }
  if (pads[1] < 0 ) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the second element of 'padding' must be greater than 0, but got: "
                             << std::to_string(pads[1]) << ".";
  }
  if (pads[2] < 0 ) {
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', the second element of 'padding' must be greater than 0, but got: "
                             << std::to_string(pads[2]) << ".";
  }
  //计算输出大小
  std::vector<int64_t> count_out_shape(x_rank);
  if (x_rank == 5){
    count_out_shape[0] = in_shape[0];
    count_out_shape[1] = in_shape[1];
    count_out_shape[2] = (in_shape[2]-1) * strides[0] - 2 * pads[0] + ksize[0];
    count_out_shape[3] = (in_shape[3]-1) * strides[1] - 2 * pads[1] + ksize[1];
    count_out_shape[4] = (in_shape[4]-1) * strides[2] - 2 * pads[2] + ksize[2];
  }
  else{
    count_out_shape[0] = in_shape[0];  
    count_out_shape[1] = (in_shape[1]-1) * strides[0] - 2 * pads[0] + ksize[0];
    count_out_shape[2] = (in_shape[2]-1) * strides[1] - 2 * pads[1] + ksize[1];
    count_out_shape[3] = (in_shape[3]-1) * strides[2] - 2 * pads[2] + ksize[2];
  }
  bool flag = true;
  if (output_shape.size() != (size_t)x_rank && output_shape.size() != 0) {
    flag = false;
  } else {
    for(int i = 0; i < x_rank && output_shape.size() != 0; i++){
      if (output_shape[i] != count_out_shape[i])
          flag = false;
    }
  }
  if (output_shape.size() == 0 && flag){
    return std::make_shared<abstract::Shape>(count_out_shape);
  }
  else{
    MS_EXCEPTION(ValueError) << "For '" << op_name << "', outputshape is wrong ";
  }
  // return std::make_shared<abstract::Shape>(count_out_shape);
}


TypePtr MaxUnpool3DInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  auto x_dtype = input_args[kInputIndex0]->BuildType();
  const std::set<TypePtr> valid_types = {kUInt8, kUInt16, kUInt32, kUInt64, kInt8, kInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  CheckAndConvertUtils::CheckTensorTypeValid("input", x_dtype, valid_types, op_name);
  return x_dtype;
}
}  // namespace

MIND_API_OPERATOR_IMPL(MaxUnpool3D, BaseOperator);
AbstractBasePtr MaxUnpool3DInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                       const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto infer_type = MaxUnpool3DInferType(primitive, input_args);
  auto infer_shape = MaxUnpool3DInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

std::vector<int64_t> MaxUnpool3D::get_ksize() const {
  auto value_ptr = GetAttr("ksize");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> MaxUnpool3D::get_strides() const {
  auto value_ptr = GetAttr("strides");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> MaxUnpool3D::get_pads() const {
  auto value_ptr = GetAttr("pads");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::vector<int64_t> MaxUnpool3D::get_output_shape() const {
  auto value_ptr = GetAttr("output_shape");
  return GetValue<std::vector<int64_t>>(value_ptr);
}

std::string MaxUnpool3D::get_format() const { return GetValue<std::string>(GetAttr(kFormat)); }

REGISTER_PRIMITIVE_EVAL_IMPL(MaxUnpool3D, prim::kPrimMaxUnpool3D, MaxUnpool3DInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
