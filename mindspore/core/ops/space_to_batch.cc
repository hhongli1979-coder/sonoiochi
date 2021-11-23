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
				auto shape_ptr = CheckAndConvertUtils::GetTensorInputShape(prim_name,input_args,0);
				std::vector<std::vector<int64_t>> paddings;
				paddings={{4,4},{6,6}};
				if(shape_ptr->IsDynamic()) {
					const int64_t input_nums=2;
					(void)CheckAndConvertUtils::CheckInteger("The length of input ", SizeToLong(input_args.size()), kEqual, input_nums, prim_name);
					}
                auto input_paddings=input_args[1];
                MS_EXCEPTION_IF_NULL(input_paddings);
                auto paddings_value=input_paddings->BuildValue();
                MS_EXCEPTION_IF_NULL(paddings_value);
                if(input_paddings->isa<abstract::AbstractTensor>()){
                    if(paddings_value->isa<tensor::Tensor>()){
                        auto _paddings=CheckAndConvertUtils::CheckTensorIntValue("paddings",paddings_value,prim_name);
                        std::cout<<"paddings 的值获取为"<<_paddings<<std::endl;

                    }
                }
//					if (input_args[1]->isa<abstract::AbstractTensor>() && !input_args[1]->BuildValue()->isa<AnyValue>() &&
//					      !input_args[1]->BuildValue()->isa<None>()) {
//						auto paddingsPtr = input_args[1]->cast<abstract::AbstractTensorPtr>();
//						MS_EXCEPTION_IF_NULL(paddingsPtr);
//						auto paddingsValuePtr = paddingsPtr->BuildValue();
//						MS_EXCEPTION_IF_NULL(paddingsValuePtr);
//						auto paddingsTensor = paddingsValuePtr->cast<tensor::TensorPtr>();
//						MS_EXCEPTION_IF_NULL(paddingsTensor);
//						auto paddingData = reinterpret_cast<int *>(paddingsTensor->data_c());
//						std::vector<int64_t> paddings0;
//						std::vector<int64_t> paddings1;
//						paddings0.push_back(static_cast<int64_t>(*(paddingData)));
//						paddings0.push_back(static_cast<int64_t>(*(paddingData+1)));
//						paddings1.push_back(static_cast<int64_t>(*(paddingData+2)));
//						paddings1.push_back(static_cast<int64_t>(*(paddingData+3)));
//					}
//				} else {
//					paddings = GetValue<std::vector<std::vector<int64_t>>>(primitive->GetAttr("paddings"));
//				}

				auto input_shape=shape_ptr->shape();
				auto input_min_shape=shape_ptr->min_shape();
				auto input_max_shape=shape_ptr->max_shape();

				const int64_t x_rank = 4;
				(void)CheckAndConvertUtils::CheckInteger("x rank", SizeToLong(input_shape.size()), kEqual, x_rank, prim_name);
				ShapeVector output_shape(input_shape.size());
				ShapeVector output_min_shape(input_shape.size());
				ShapeVector output_max_shape(input_shape.size());
				auto block_size = GetValue<int64_t>(primitive->GetAttr("block_size"));
				//  auto paddings = GetValue<std::vector<std::vector<int64_t>>>(primitive->GetAttr("paddings"));
				const size_t kDimsOffset = 2;
				for (size_t i = 0; i < kDimsOffset; i++) {
					if(input_shape[i+2]==-1) {
						output_shape[i+2]=-1;
					} else {
						auto width_or_height_of_shape = input_shape[i + 2] + paddings[i][0] + paddings[i][1];
						(void)CheckAndConvertUtils::CheckInteger("height of input shape", width_or_height_of_shape % block_size, kEqual,
						                                             0, prim_name);
						output_shape[i + 2] = width_or_height_of_shape / block_size;
					}
					auto width_or_height_of_min_shape = input_min_shape[i + 2] + paddings[i][0] + paddings[i][1];
					auto width_or_height_of_max_shape = input_max_shape[i + 2] + paddings[i][0] + paddings[i][1];
					(void)CheckAndConvertUtils::CheckInteger("height of input shape", width_or_height_of_min_shape % block_size, kEqual,
					                                             0, prim_name);
					(void)CheckAndConvertUtils::CheckInteger("width of input shape", width_or_height_of_max_shape % block_size, kEqual,
					                                             0, prim_name);
					output_min_shape[i + 2] = width_or_height_of_min_shape / block_size;
					output_max_shape[i + 2] = width_or_height_of_max_shape / block_size;
				}
				output_shape[0] = (input_shape[0] == -1)?-1:input_shape[0]*block_size*block_size;
				output_min_shape[0] = (input_min_shape[0]*block_size*block_size);
				output_max_shape[0] = (input_max_shape[0]*block_size*block_size);
				output_shape[1] = input_shape[1];
				;
				output_min_shape[1] = input_min_shape[1];
				output_max_shape[1] = input_max_shape[1];
				std::cout<<"测试C++测的shape函数是否跑通"<<std::endl;
				std::cout<<"block_size为"<<block_size<<std::endl;
				std::cout<<"paddings为"<<paddings<<std::endl;
				std::cout<<"input_shape为"<<input_shape<<std::endl;
				std::cout<<"input_min_shape为"<<input_min_shape<<std::endl;
				std::cout<<"input_max_shape为"<<input_max_shape<<std::endl;
				std::cout<<"output_shape"<<output_shape<<std::endl;
				std::cout<<"output_min_shape"<<output_min_shape<<std::endl;
				std::cout<<"output_max_shape"<<output_max_shape<<std::endl;
				return std::make_shared<abstract::Shape>(output_shape,output_min_shape,output_max_shape);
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
		void SpaceToBatch::set_block_size(const int64_t block_size) {
			(void)this->AddAttr(kBlockSize, MakeValue<int64_t>(block_size));
		}
		int64_t SpaceToBatch::get_block_size() const {
			return GetValue<int64_t>(GetAttr(kBlockSize));
		}
		void SpaceToBatch::Init(const int64_t block_size) {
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