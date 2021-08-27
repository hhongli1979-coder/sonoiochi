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

#include "ops/grad/dilation2d_backprop_input.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/log_adapter.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {

namespace {

    abstract::ShapePtr Dilation2DBackpropInputInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
        MS_EXCEPTION_IF_NULL(primitive);
        auto prim_name = primitive->name();
        (void)CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 3, primitive->name());
        for (const auto &item : input_args) {
            MS_EXCEPTION_IF_NULL(item);
        }
        // Get input shape
        auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
        auto filter_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
        auto out_backprop_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[2]->BuildShape())[kShape];
        // Check inputs' dimension
        (void)CheckAndConvertUtils::CheckInteger("x shape size", SizeToLong(x_shape.size()), kEqual, 4, primitive->name());
        (void)CheckAndConvertUtils::CheckInteger("filter shape size", SizeToLong(filter_shape.size()), kEqual, 3, primitive->name());
        (void)CheckAndConvertUtils::CheckInteger("out_backprop size", SizeToLong(out_backprop_shape.size()), kEqual, 4, primitive->name());
        std::string data_format = GetValue<std::string>(primitive->GetAttr("format"));
        std::string pad_mode = GetValue<std::string>(primitive->GetAttr("pad_mode"));
        std::vector<int64_t> stride = GetValue<std::vector<int64_t>>(primitive->GetAttr("stride"));
        std::vector<int64_t> dilation = GetValue<std::vector<int64_t>>(primitive->GetAttr("dilation"));
        auto n_axis = 0;
        auto h_axis = 1;
        auto w_axis = 2;
        auto c_axis = 3;
        if(data_format == "NCHW"){
            c_axis = 1;
            h_axis = 2;
            w_axis = 3;
        }
        // Check filter depth
        if (x_shape[c_axis] != filter_shape[c_axis-1]){
            MS_EXCEPTION(ValueError) <<  "For " << prim_name << ", x and filter must have the same depth: " << x_shape[c_axis] << " vs " << filter_shape[2];
        }
        auto x_h = x_shape[h_axis];
        auto x_w = x_shape[w_axis];
        auto stride_h =  stride[h_axis];
        auto stride_w = stride[w_axis];
        auto dilation_h = dilation[h_axis];
        auto dilation_w = dilation[w_axis];
        auto filter_h = filter_shape[h_axis-1];
        auto filter_w = filter_shape[w_axis-1];
        auto window_h = (filter_h - 1) * dilation_h + 1;
        auto window_w = (filter_w - 1) * dilation_w + 1;
        // Check window,stride and dilation
        if (window_w < 1 || window_w > 255 || window_h < 1 || window_h > 255 || window_h * window_w > 512){
            MS_EXCEPTION(ValueError) << "For " << prim_name << ", size of window which is equal to (filter-1)*dilation+1"
                "is not supported, the range of window should be [1, 255] and window_h * window_w should be less than or equal to" 
                " 512, but window_w is " << window_w << " and window_h is" << window_h;
        }
        if (stride_h < 1 || stride_h > 255 || stride_w < 1 || stride_w > 255){
            MS_EXCEPTION(ValueError) << "For " << prim_name << ", size of stride is not supported, the range of " 
                "stride should be [1, 255], but stride_h is " << stride_h << " and stride_w is" << stride_w;
        }  
        if (window_w > x_w or window_h > x_h){
            MS_EXCEPTION(ValueError) << "For " << prim_name << ", size of window which is equal to (filter-1)*dilation+1 " 
                 "should not be bigger than size of x, but (window_h, window_w) is (" << window_h << ", " << window_w 
                 << ") and (x_h, x_w) is (" << x_h << ", " << x_w << ")";
        }
        // Check out_backprop
        int64_t out_h = -1;
        int64_t out_w = -1;
        if(pad_mode == "VALID"){
            out_h = static_cast<int64_t>(std::ceil(((x_h * 1.0) - dilation_h * (filter_h - 1)) / stride_h));
            out_w = static_cast<int64_t>(std::ceil(((x_w * 1.0) - dilation_w * (filter_w - 1)) / stride_w));
            out_h = out_h >= 1 ? out_h : 1L;
            out_w = out_w >= 1 ? out_w : 1L;
           
        }else if(pad_mode == "SAME"){
            out_h = static_cast<int64_t>(std::ceil((x_h * 1.0) / stride_h));
            out_w = static_cast<int64_t>(std::ceil((x_w * 1.0) / stride_w));
            out_h = out_h >= 1 ? out_h : 1L;
            out_w = out_w >= 1 ? out_w : 1L;
        }
        std::vector<int64_t> e_out_backprop(4); 
        e_out_backprop[n_axis] = x_shape[n_axis];
        e_out_backprop[h_axis] = out_h;
        e_out_backprop[w_axis] = out_w;
        e_out_backprop[c_axis] =  x_shape[c_axis];
        if(x_shape[n_axis] != out_backprop_shape[n_axis] || out_h != out_backprop_shape[h_axis] || out_w != out_backprop_shape[w_axis] || x_shape[c_axis] != out_backprop_shape[c_axis] ){
            MS_EXCEPTION(ValueError) << "For " << prim_name << ", the shape of out_backprop should be [" << e_out_backprop[0] << ", " << e_out_backprop[1] << ", " 
                                     << e_out_backprop[2] << ", " << e_out_backprop[3] <<"], but got [" << out_backprop_shape[0] << ", " << out_backprop_shape[1] << ", " 
                                     << out_backprop_shape[2] << ", " << out_backprop_shape[3] <<"]";
        }
        // Return out_backprop shape
        return std::make_shared<abstract::Shape>(x_shape);
    }

    TypePtr Dilation2DBackpropInputInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
        MS_EXCEPTION_IF_NULL(prim);
        auto prim_name = prim->name();
        (void)CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 3, prim->name());
        for (const auto &item : input_args) {
            MS_EXCEPTION_IF_NULL(item);
        }
        std::map<std::string, TypePtr> types;
        types.emplace("x", input_args[0]->BuildType());
        types.emplace("filter", input_args[1]->BuildType());
        types.emplace("out_backprop", input_args[2]->BuildType());
        std::set<TypePtr> valid_type = {kFloat16, kFloat32};
        (void)CheckAndConvertUtils::CheckTensorTypeSame(types, valid_type, prim_name);
        return input_args[0]->BuildType();
    }



}

AbstractBasePtr Dilation2DBackpropInputInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(Dilation2DBackpropInputInferType(primitive, input_args),
                                                    Dilation2DBackpropInputInferShape(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(Dilation2DBackpropInput, prim::kPrimDilation2DBackpropInput, Dilation2DBackpropInputInfer, nullptr,
                             true);

} //namespace ops
} // namespce mindspore

