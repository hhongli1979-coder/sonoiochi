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

#include "im2col.h"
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
            constexpr auto kIm2colInputsNum = 1;
            abstract::ShapePtr InferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
                MS_EXCEPTION_IF_NULL(primitive);
                auto prim_name = primitive->name();
                CheckAndConvertUtils::CheckInteger("Im2col_infer_shape", input_args.size(),
                                                   kEqual, kIm2colInputsNum, prim_name);
                auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
                CheckAndConvertUtils::CheckInteger("x rank", x_shape.size(), kEqual, 4, prim_name);
                std::set<TypePtr> valid_x_type = {TypeIdToType(kObjectTypeTensorType), TypeIdToType(kObjectTypeTuple)};
                CheckAndConvertUtils::CheckSubClass("input_x", input_args[0]->BuildType(), valid_x_type, prim_name);
                auto in_batch = x_shape[0];
                auto in_channel = x_shape[1];
                auto in_h = x_shape[2];
                auto in_w = x_shape[3];

                auto kernel_size = GetValue<std::vector<int64_t>>(primitive->GetAttr("ksizes"));
                auto kernel_size_h = kernel_size[0];
                auto kernel_size_w = kernel_size[1];

                auto dilation = GetValue<std::vector<int64_t>>(primitive->GetAttr("dilations"));
                auto dilation_h = dilation[0];
                auto dilation_w = dilation[1];

                auto stride = GetValue<std::vector<int64_t>>(primitive->GetAttr("strides"));
                auto stride_h = stride[0];
                auto stride_w = stride[1];

                auto pad_list = GetValue<std::vector<int64_t>>(primitive->GetAttr("pads"));
                auto pad_h_top = pad_list[0];
                auto pad_h_bottom = pad_list[1];
                auto pad_w_left = pad_list[2];
                auto pad_w_right = pad_list[3];

                auto out_batch = in_batch;
                auto out_channel = kernel_size_h * kernel_size_w * in_channel;
                auto effective_filter_size_h = (kernel_size_h - 1) * dilation_h + 1;
                auto effective_filter_size_w = (kernel_size_w - 1) * dilation_w + 1;

                auto pad_mode_ptr = primitive->GetAttr("padding_mode");
                int64_t pad_mode;
                CheckAndConvertUtils::GetPadModEnumValue(pad_mode_ptr, &pad_mode, false);
                if (pad_mode == PadMode::VALID) {
                    auto out_h = int((in_h - effective_filter_size_h + stride_h) / stride_h);
                    auto out_w = int((in_w - effective_filter_size_w + stride_w) / stride_w);
                    std::vector<int64_t> out_shape = {out_batch, out_channel, out_h, out_w};
                    return std::make_shared<abstract::Shape>(out_shape);
                } else if (pad_mode == PadMode::SAME) {
                    auto out_h = int((in_h + stride_h - 1) / stride_h);
                    auto out_w = int((in_w + stride_w - 1) / stride_w);
                    std::vector<int64_t> out_shape = {out_batch, out_channel, out_h, out_w};
                    return std::make_shared<abstract::Shape>(out_shape);
                } else {
                    auto out_h = int((in_h + pad_h_top + pad_h_bottom -
                            (dilation_h * (kernel_size_h-1) + 1))/stride_h + 1);
                    auto out_w = int((in_w + pad_w_left + pad_w_right -
                            (dilation_w * (kernel_size_w-1) + 1))/stride_w + 1);
                    std::vector<int64_t> out_shape = {out_batch, out_channel, out_h, out_w};
                    return std::make_shared<abstract::Shape>(out_shape);
                }
            }

            TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
                MS_EXCEPTION_IF_NULL(primitive);
                auto prim_name = primitive->name();
                for (const auto &item : input_args) {
                    MS_EXCEPTION_IF_NULL(item);
                }

                // InferType
                std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt8, kUInt8};
                auto infer_type = input_args[0]->BuildType();
                auto out_type = CheckAndConvertUtils::CheckTensorTypeValid("Im2col_infer_type", infer_type,
                                                                           valid_types, prim_name);
                return out_type;
            }
        }  // namespace
        AbstractBasePtr Im2colInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) {
            return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                              InferShape(primitive, input_args)->shape());
        }
        REGISTER_PRIMITIVE_EVAL_IMPL(Im2col, prim::kPrimIm2col, Im2colInfer, nullptr, true);
    }  // namespace ops
}  // namespace mindspore