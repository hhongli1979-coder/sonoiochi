/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "ops/space_to_batch.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include <assert.h>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include <iostream>
namespace mindspore {
	namespace ops {
		namespace {
			abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
				MS_EXCEPTION_IF_NULL(primitive);
				auto prim_name = primitive->name();
				auto shapeMap = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->GetShapeTrack());
				auto x_shape = shapeMap[kShape];
                auto min_shape = shapeMap[kMinShape];
                auto max_shape = shapeMap[kMaxShape];
                const int64_t x_rank = 4;
                (void)CheckAndConvertUtils::CheckInteger("input_x rank", SizeToLong(x_shape.size()), kEqual, x_rank, prim_name);
                auto out_shape = x_shape;
			    auto block_size = GetValue<int64_t>(primitive->GetAttr("block_size"));
				auto paddings = GetValue<std::vector<std::vector<int64_t>>>(primitive->GetAttr("paddings"));
				const size_t kDimsOffset = 2;
				int64_t n_of_nchw=0;
				for (size_t i = 0; i < kDimsOffset; i++) {
				     auto pad=paddings[i][0]+paddings[i][1]+x_shape[kDimsOffset+i];
                    if (pad % block_size != 0) {
                        MS_EXCEPTION(ValueError) << prim_name << " input_x dimension "<<kDimsOffset+i<<" plus paddings's height and paddings's height " << out_shape[0]
                             << " should be divisible by block_size " << block_size;

                    }
                    out_shape[kDimsOffset+i]=pad/block_size;
				}
				if (min_shape.empty() || max_shape.empty()) {
                    return std::make_shared<abstract::Shape>(out_shape);
                }
                if(x_shape[n_of_nchw]!=-1){
				    out_shape[n_of_nchw]=x_shape[n_of_nchw]*block_size*block_size;
				}
                auto out_min=min_shape;
                auto out_max=max_shape;
                for (size_t i = 0; i < kDimsOffset; i++) {
				     auto pad_min=paddings[i][0]+paddings[i][1]+min_shape[kDimsOffset+i];
				     auto pad_max=paddings[i][0]+paddings[i][1]+min_shape[kDimsOffset+i];
                    if (pad_min % block_size != 0) {
                        MS_EXCEPTION(ValueError) << prim_name << " input_x's min_shape dimension "<<kDimsOffset+i<<" plus paddings's height and paddings's height " << out_shape[0]
                             << " should be divisible by block_size " << block_size;

                    }
                    if (pad_max % block_size != 0) {
                        MS_EXCEPTION(ValueError) << prim_name << " input_x's max_shape dimension "<<kDimsOffset+i<<" plus paddings's height and paddings's height " << out_shape[0]
                             << " should be divisible by block_size " << block_size;

                    }
                    out_min[kDimsOffset+i]=pad_min/block_size;
                    out_max[kDimsOffset+i]=pad_max/block_size;
				}

                out_min[0]=min_shape[0]*block_size*block_size;
                out_max[0]=max_shape[0]*block_size*block_size;
				std::cout<<"测试C++测的shape函数是否跑通"<<std::endl;
				std::cout<<"outshape为"<<out_shape<<std::endl;
				std::cout<<"out_min为"<<out_min<<std::endl;
				std::cout<<"out_max为"<<out_max<<std::endl;
		return std::make_shared<abstract::Shape>(out_shape,out_min,out_max);
			}
			TypePtr InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
				if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr arg) {
					return arg == nullptr;
				}
				)) {
					MS_LOG(EXCEPTION) << "nullptr";
				}
				const std::set<TypePtr> valid_types = {
					kInt8, kInt32, kInt64, kFloat16, kFloat32
				}
				;
				std::map<std::string, TypePtr> types;
				(void)types.emplace("x", input_args[0]->BuildType());
				return CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim->name());
			}
		}
		// namespace
		void SpaceToBatch::set_paddings(const std::vector<std::vector<int64_t>> &paddings) {
        (void)this->AddAttr(kPaddings, MakeValue(paddings));
        int64_t h = SizeToLong(paddings.size());
          int64_t w = SizeToLong(paddings[0].size());
        std::vector<int64_t> temp_w = {2, 2};
        CheckAndConvertUtils::Check(kPaddings, {h, w}, kEqual, "paddings_shape(2,2)", temp_w, this->name());
        for (size_t i = 0; i < LongToSize(h); i++) {
            for (size_t j = 0; j < LongToSize(w); j++) {
            (void)CheckAndConvertUtils::CheckInteger(kPadding, paddings[i][j], kGreaterEqual, 0, this->name());
         }
        }
        }

		void SpaceToBatch::set_block_size(const int64_t block_size) {
			(void)this->AddAttr(kBlockSize, MakeValue<int64_t>(block_size));
		}
		int64_t SpaceToBatch::get_block_size() const {
			return GetValue<int64_t>(GetAttr(kBlockSize));
		}
		std::vector<std::vector<int64_t>> SpaceToBatch::get_paddings() const {
        auto value_ptr = GetAttr(kPaddings);
        return GetValue<std::vector<std::vector<int64_t>>>(value_ptr);
        }
		void SpaceToBatch::Init(const int64_t block_size, const std::vector<std::vector<int64_t>> &paddings) {
			std::cout<<"block_size为"<<block_size<<std::endl;
			this->set_block_size(block_size);
		}
		AbstractBasePtr SpaceToBatchInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
		                                  const std::vector<AbstractBasePtr> &input_args) {
			return abstract::MakeAbstract(InferShape(primitive, input_args),
			                                                    InferType(primitive, input_args));
		}
		REGISTER_PRIMITIVE_EVAL_IMPL(SpaceToBatch,prim::kPrimSpaceToBatch,SpaceToBatchInfer,nullptr,true);
	}
	// namespace ops
}
// namespace mindspore