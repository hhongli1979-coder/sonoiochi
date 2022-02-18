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

#include "ops/max_pool3d_with_argmax.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
namespace {
const size_t kzero = 0;
const size_t kone = 1;
const size_t ktwo = 2;
const size_t kthree = 3;
const size_t kfive = 5;
const size_t DIM_SIZE1 = 1;
const size_t DIM_SIZE3 = 3;
const size_t DIM_SIZE5 = 5;
ShapeVector ksizeList;
ShapeVector stridesList;
ShapeVector padsList;
ShapeVector dilationList;

TuplePtr MaxPool3DWithArgmaxInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kInt8,   kInt16,  kInt32,   kInt64,   kUInt8,  kUInt16,
                                         kUInt32, kUInt64, kFloat16, kFloat32, kFloat64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("input", input_args[kzero]->BuildType(), valid_types, prim->name());
  auto output_dtype = input_args[kzero]->BuildType();
  auto Targmax = GetValue<std::string>(prim->GetAttr("argmax_type"));
  TypePtr argmax_dtype;
  if (Targmax == "int32") {
    argmax_dtype = std::make_shared<TensorType>(kInt32);
  } else if (Targmax == "int64") {
    argmax_dtype = std::make_shared<TensorType>(kInt64);
  } else {
    MS_EXCEPTION(TypeError) << "The type of argmax should be int32 or int64 ";
  }
  std::vector<TypePtr> type_list = {output_dtype, argmax_dtype};
  return std::make_shared<Tuple>(type_list);
}

abstract::TupleShapePtr MaxPool3DWithArgmaxInferShape(const PrimitivePtr &prim,
                                                      const std::vector<AbstractBasePtr> &input_args) {
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("x_shape", x_shape.size(), kEqual, kfive, prim->name());
  if (prim->GetAttr("ksize")->isa<Int64Imm>()) {
    auto ksize = GetValue<int64_t>(prim->GetAttr("ksize"));
    ksizeList.insert(ksizeList.end(), kthree, ksize);
  } else {
    auto ksize = GetValue<std::vector<int64_t>>(prim->GetAttr("ksize"));
    if (ksize.size() == DIM_SIZE1) {
      ksizeList.insert(ksizeList.end(), kthree, ksize[kInputIndex0]);
    } else {
      ksizeList.push_back(ksize[kInputIndex0]);
      ksizeList.push_back(ksize[kInputIndex1]);
      ksizeList.push_back(ksize[kInputIndex2]);
    }
  }
  if (prim->GetAttr("strides")->isa<Int64Imm>()) {
    auto strides = GetValue<int64_t>(prim->GetAttr("strides"));
    stridesList.insert(stridesList.end(), kthree, strides);
  } else {
    auto strides = GetValue<std::vector<int64_t>>(prim->GetAttr("strides"));
    if (strides.size() == DIM_SIZE1) {
      stridesList.insert(stridesList.end(), kthree, strides[kInputIndex0]);
    } else {
      stridesList.push_back(strides[kInputIndex0]);
      stridesList.push_back(strides[kInputIndex1]);
      stridesList.push_back(strides[kInputIndex2]);
    }
  }
  if (prim->GetAttr("pads")->isa<Int64Imm>()) {
    auto pads = GetValue<int64_t>(prim->GetAttr("pads"));
    padsList.insert(padsList.end(), kthree, pads);
  } else {
    auto pads = GetValue<std::vector<int64_t>>(prim->GetAttr("pads"));
    if (pads.size() == DIM_SIZE1) {
      padsList.insert(padsList.end(), kthree, pads[kInputIndex0]);
    } else {
      padsList.push_back(pads[kInputIndex0]);
      padsList.push_back(pads[kInputIndex1]);
      padsList.push_back(pads[kInputIndex2]);
    }
  }
  if (prim->GetAttr("dilation")->isa<Int64Imm>()) {
    auto dilation = GetValue<int64_t>(prim->GetAttr("dilation"));
    dilationList.insert(dilationList.end(), kthree, dilation);
  } else {
    auto dilation = GetValue<std::vector<int64_t>>(prim->GetAttr("dilation"));
    if (dilation.size() == DIM_SIZE1) {
      dilationList.insert(dilationList.end(), kthree, dilation[kInputIndex0]);
    } else if (dilation.size() == DIM_SIZE3) {
      dilationList.push_back(dilation[kInputIndex0]);
      dilationList.push_back(dilation[kInputIndex1]);
      dilationList.push_back(dilation[kInputIndex2]);
    } else if (dilation.size() == DIM_SIZE5) {
      dilationList.push_back(dilation[kInputIndex2]);
      dilationList.push_back(dilation[kInputIndex3]);
      dilationList.push_back(dilation[kInputIndex4]);
    }
  }
  auto ceil_mode = GetValue<bool>(prim->GetAttr("ceil_mode"));
  // ceil_mode: when True, will use ceil instead of floor to compute the output shape
  auto N_in = x_shape[kInputIndex0];
  auto C_in = x_shape[kInputIndex1];
  auto D_in = x_shape[kInputIndex2];
  auto H_in = x_shape[kInputIndex3];
  auto W_in = x_shape[kInputIndex4];
  auto D_out = 0;
  auto H_out = 0;
  auto W_out = 0;
  if (ceil_mode == false) {
    D_out =
      ((D_in + ktwo * padsList[kInputIndex0] - dilationList[kInputIndex0] * (ksizeList[kInputIndex0] - kone) - kone) /
       stridesList[kInputIndex0]) +
      kone;
    H_out =
      ((H_in + ktwo * padsList[kInputIndex1] - dilationList[kInputIndex1] * (ksizeList[kInputIndex1] - kone) - kone) /
       stridesList[kInputIndex1]) +
      kone;
    W_out =
      ((W_in + ktwo * padsList[kInputIndex2] - dilationList[kInputIndex2] * (ksizeList[kInputIndex2] - kone) - kone) /
       stridesList[kInputIndex2]) +
      kone;
  } else {
    D_out = ((D_in + ktwo * padsList[kInputIndex0] - dilationList[kInputIndex0] * (ksizeList[kInputIndex0] - kone) -
              ktwo + stridesList[kInputIndex0]) /
             stridesList[kInputIndex0]) +
            kone;
    H_out = ((H_in + ktwo * padsList[kInputIndex1] - dilationList[kInputIndex1] * (ksizeList[kInputIndex1] - kone) -
              ktwo + stridesList[kInputIndex1]) /
             stridesList[kInputIndex1]) +
            kone;
    W_out = ((W_in + ktwo * padsList[kInputIndex2] - dilationList[kInputIndex2] * (ksizeList[kInputIndex2] - kone) -
              ktwo + stridesList[kInputIndex2]) /
             stridesList[kInputIndex2]) +
            kone;
  }
  ShapeVector output_shape = {N_in, C_in, D_out, H_out, W_out};
  ShapeVector argmax_shape = output_shape;
  std::vector<abstract::BaseShapePtr> shape_list = {std::make_shared<abstract::Shape>(output_shape),
                                                    std::make_shared<abstract::Shape>(argmax_shape)};
  return std::make_shared<abstract::TupleShape>(shape_list);
}
}  // namespace

AbstractBasePtr MaxPool3DWithArgmaxInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  const int64_t input_num = 1;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = MaxPool3DWithArgmaxInferType(primitive, input_args);
  auto infer_shape = MaxPool3DWithArgmaxInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(MaxPool3DWithArgmax, prim::kPrimMaxPool3DWithArgmax, MaxPool3DWithArgmaxInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
