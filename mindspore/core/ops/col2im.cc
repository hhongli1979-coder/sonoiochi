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

#include "col2im.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "../ir/dtype/tensor_type.h"
#include "../utils/check_convert_utils.h"
#include "../abstract/primitive_infer_map.h"

namespace mindspore {
    namespace ops {
        namespace {
            constexpr auto kCol2imInputsNum = 2;
            std::vector<int64_t> GetOutputSizeValue(const AbstractBasePtr &output_size_arg, const std::string &op_name) {
                std::vector<int64_t> output_size_value;
                if (output_size_arg->isa<abstract::AbstractTensor>()) {  // num_segments is Tensor
                    auto output_size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(output_size_arg->BuildShape())[kShape];
                    CheckAndConvertUtils::CheckInteger("output_size rank", output_size_shape.size(), kEqual, 1, op_name);
                    CheckAndConvertUtils::CheckInteger("output_size value size", output_size_shape[0], kEqual, 2, op_name);
                    auto output_size = output_size_arg->cast<abstract::AbstractTensorPtr>();
                    MS_EXCEPTION_IF_NULL(output_size);
                    auto output_size_value_ptr = output_size->BuildValue();
                    if (output_size_value_ptr == nullptr) {
                        MS_LOG(ERROR) << "For Col2im operation, output_size must be constant value.";
                    }
                    auto output_size_tensor = output_size_value_ptr->cast<tensor::TensorPtr>();
                    MS_EXCEPTION_IF_NULL(output_size_tensor);
                    int32_t *tensor_value = static_cast<int32_t *>(output_size_tensor->data_c());
                    output_size_value.push_back(tensor_value[0]);
                    output_size_value.push_back(tensor_value[1]);
                } else if (output_size_arg->isa<abstract::AbstractTuple>()) {  // output_size is tuple
                    auto output_size = output_size_arg->cast<abstract::AbstractTuplePtr>();
                    output_size_value = GetValue<std::vector<int64_t>>(output_size_arg->BuildValue());
                } else {
                    MS_LOG(EXCEPTION) << "output_size incorrect type in " << op_name;
                }
                MS_LOG(INFO) << "output_size_value" << output_size_value;
                return output_size_value;
            }

            abstract::ShapePtr InferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
                MS_EXCEPTION_IF_NULL(primitive);
                auto prim_name = primitive->name();
                CheckAndConvertUtils::CheckInteger("col2im_infer_shape", input_args.size(),
                                                   kEqual, kCol2imInputsNum, prim_name);
                auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
                CheckAndConvertUtils::CheckInteger("x rank", x_shape.size(), kEqual, 4, prim_name);
                std::set<TypePtr> valid_x_type = {TypeIdToType(kObjectTypeTensorType), TypeIdToType(kObjectTypeTuple)};
                CheckAndConvertUtils::CheckSubClass("input_x", input_args[1]->BuildType(), valid_x_type, prim_name);

                auto output_size_value = GetOutputSizeValue(input_args[1], prim_name);
                auto kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr(kKernelSize));
                auto kernel_size_h = kernel_size[0];
                auto kernel_size_w = kernel_size[1];
                auto dilation = GetValue<std::vector<int64_t>>(primitive->GetAttr(kDilation));
                auto dilation_h = dilation[0];
                auto dilation_w = dilation[1];
                auto stride = GetValue<std::vector<int64_t>>(primitive->GetAttr(kStride));
                auto stride_h = stride[0];
                auto stride_w = stride[1];
                auto pad_list = GetValue<std::vector<int64_t>>(primitive->GetAttr(kPadding));
                auto pad_list_h = pad_list[0];
                auto pad_list_w = pad_list[1];

                int64_t input_h =
                        floor((output_size_value[0] + 2 * pad_list_h - dilation_h *
                        (kernel_size_h - 1) - 1) / stride_h) + 1;
                int64_t input_w =
                        floor((output_size_value[1] + 2 * pad_list_w - dilation_w *
                        (kernel_size_w - 1) - 1) / stride_w) + 1;
                CheckAndConvertUtils::CheckInteger("x_shape[2](ksize_h * ksize_w): ",
                                                   x_shape[2], kEqual, kernel_size_h * kernel_size_w, prim_name);

                CheckAndConvertUtils::CheckInteger("x_shape[3](ho * wo): ",
                                                   x_shape[3], kEqual, input_h * input_w, prim_name);

                std::vector<int64_t> out_shape = {x_shape[0], x_shape[1], output_size_value[0], output_size_value[1]};

                return std::make_shared<abstract::Shape>(out_shape);
            }

            TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
                MS_EXCEPTION_IF_NULL(primitive);
                auto prim_name = primitive->name();
                for (const auto &item : input_args) {
                    MS_EXCEPTION_IF_NULL(item);
                }
                // InferType
                std::set<TypePtr> valid_types = {kFloat16, kFloat32};
                auto infer_type = input_args[0]->BuildType();
                auto output_size_type = input_args[1]->BuildType();
                auto out_type = CheckAndConvertUtils::CheckTensorTypeValid("col2im_infer_type", infer_type,
                                                                           valid_types, prim_name);
                if (IsIdentidityOrSubclass(output_size_type, TypeIdToType(kObjectTypeTensorType))) {
                    CheckAndConvertUtils::CheckTensorTypeValid("output_size_type", output_size_type,
                                                               {kInt32}, prim_name);
                }
                return out_type;
            }
        }  // namespace
        AbstractBasePtr Col2imInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
            return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                              InferShape(primitive, input_args)->shape());
        }
        REGISTER_PRIMITIVE_EVAL_IMPL(Col2im, prim::kPrimCol2im, Col2imInfer, nullptr, true);
    }  // namespace ops
}  // namespace mindspore