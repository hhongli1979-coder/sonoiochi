/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "ops/sparse_concat.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
using mindspore::abstract::AbstractTensor;
using mindspore::abstract::AbstractTuple;
namespace {
constexpr auto kExpandNonconcatDim = "expand_nonconcat_dim";

inline void CheckSparseConcatShape(const size_t sparse_shape_size, const size_t expected_dim, const std::string &arg_name) {
    if(sparse_shape_size != expected_dim) {
        MS_EXCEPTION(mindspore::ValueError) << arg_name << "must be a " << expected_dim <<
        "-dimension, but got a " << sparse_shape_size << "-dimension in SparseConcat.";
    }
}    
}//namespace

std::vector<TypePtr> SparseConcatInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
    auto prim_name = primitive->name();
    if(!input_args[1]->isa<abstract::AbstractTuple>() &&
       !input_args[1]->isa<abstract::AbstractList>()) {
      MS_EXCEPTION(mindspore::ValueError) << "For " << prim_name <<
        "the sp_input must be a list or tuple of sparse tensor. but got: " 
        << input_args[1]->ToString() << ".";
    }
    auto inputs_indices = input_args[1]->isa<abstract::AbstractTuple>() ?
                          input_args[1]->cast<abstract::AbstractTuplePtr>()->elements():
                          input_args[1]->cast<abstract::AbstractListPtr>()->elements();

    if(!input_args[2]->isa<abstract::AbstractTuple>() &&
       !input_args[2]->isa<abstract::AbstractList>()) {
      MS_EXCEPTION(mindspore::ValueError) << "For " << prim_name <<
        "the sp_input must be a list or tuple of sparse tensor. but got: "
        << input_args[2]->ToString() << ".";
    }
    auto inputs_values = input_args[2]->isa<abstract::AbstractTuple>() ?
                         input_args[2]->cast<abstract::AbstractTuplePtr>()->elements():
                         input_args[2]->cast<abstract::AbstractListPtr>()->elements();

    if(!input_args[3]->isa<abstract::AbstractTuple>() &&
       !input_args[3]->isa<abstract::AbstractList>()) {
      MS_EXCEPTION(mindspore::ValueError) << "For " << prim_name <<
        "the sp_input must be a list or tuple of sparse tensor. but got: "
        << input_args[3]->ToString() << ".";
    }
    auto inputs_shapes = input_args[3]->isa<abstract::AbstractTuple>() ?
                         input_args[3]->cast<abstract::AbstractTuplePtr>()->elements():
                         input_args[3]->cast<abstract::AbstractListPtr>()->elements();
    std::map<std::string, TypePtr> indics_types;
    std::map<std::string, TypePtr> values_types;
    std::map<std::string, TypePtr> shape_types;
    if((inputs_indces.size() != inputs_values.size()) || (inputs_indces.size() != inputs_shapes.size())) {
      MS_EXCEPTION(mindspore::ValueError) << "the sp_input is not a COO tensor, because the COO tensor indices number is " <<
      inputs_indces.size() << " but values number is " << inputs_values.size() << " and shape number is " << 
      inputs_shapes.size() << ".";
    }
    for(unsigned int i=0; i<inputs_indices.size()/3; i++) {
      std::string elementi = "element" + std::to_string(i);
      (void)indics_types.emplace(elementi, inputs_indices[i]->BuildType()); //indics type
      (void)values_types.emplace(elementi, inputs_values[i]->BuildType());
      (void)shape_types.emplace(elementi, inputs_shapes[i]->BuildType());
    }
    std::vector<TypePtr> out_type = {};
    out_type.push_back(inputs_indices[0]->BuildType());
    out_type.push_back(inputs_values[1]->BuildType());
    out_type.push_back(inputs_shapes[2]->BuildType());
    return out_type;
}

std::vector<abstract::ShapePtr> SparseConcatInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto inputs_indices = input_args[1]->isa<abstract::AbstractTuple>() ?
                        input_args[1]->cast<abstract::AbstractTuplePtr>()->elements():
                        input_args[1]->cast<abstract::AbstractListPtr>()->elements();
  auto indics_element0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
                               inputs_elements[0]->BuildShape())[kShape];
  auto indics_element0_rank = indics_element0_shape.size();
  CheckSparseConcatShape(indics_element0_rank, 2, "shape");

  auto inputs_values = input_args[2]->isa<abstract::AbstractTuple>() ?
                       input_args[2]->cast<abstract::AbstractTuplePtr>()->elements():
                       input_args[2]->cast<abstract::AbstractListPtr>()->elements();
  auto values_element0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
                               inputs_values[0]->BuildShape())[kShape];
  auto values_element0_rank = values_element0_shape.size();
  CheckSparseConcatShape(values_element0_rank, 1, "shape");

  auto inputs_shapes = input_args[3]->isa<abstract::AbstractTuple>() ?
                       input_args[3]->cast<abstract::AbstractTuplePtr>()->elements():
                       input_args[3]->cast<abstract::AbstractListPtr>()->elements();  
  auto shapes_element0_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
                               inputs_shapes[0]->BuildShape())[kShape];
  auto shapes_element0_rank = shapes_element0_shape.size();
  CheckSparseConcatShape(shapes_element0_rank, 1, "shape");
  if(indics_element0_shape[1] != shapes_element0_shape[0]) {
    MS_EXCEPTION(mindspore::ValueError) << "the indics shape rank is " <<  indics_element0_shape[1]
    << "but the shape rank is " << shapes_element0_shape[0] << "."; 
  }
  if(indics_element0_shape[1] != values_element0_shape[0]) {
    MS_EXCEPTION(mindspore::ValueError) << "the indics element number is " <<  indics_element0_shape[1]
    << "but the value element number is " << values_element0_shape[0] << "."; 
  }
  std::vector<int64_t> out_indics_shape = {};
  out_indics_shape.push_back(-1);
  out_indics_shape.push_back(indics_element0_shape[1]);
  std::vector<int64_t> out_values_shape = {-1};
  auto out_shape_shape = shapes_element0_shape;
  auto expand_nonconcat_dim = GetValue<bool>(primitive->GetAttr(kExpandNonconcatDim));
  for(unsigned int i=0; i<inputs_indices.size(); i++) {
    auto indics_element_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
                                inputs_indices[i]->BuildShape())[kShape];
    auto values_element_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
                                inputs_values[i]->BuildShape())[kShape];  
    auto shapes_element_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(
                                inputs_shapes[i]->BuildShape())[kShape];  
    out_indics_shape[0] += indics_element_shape[0];
    out_values_shape[0] += values_element_shape[0];
    if(expand_nonconcat_dim != false) {
      MS_EXCEPTION(mindspore::ValueError) << "expand_nonconcat_dim unsupport now.";
    }                
    else{
      if((out_indics_shape[1] != indics_element_shape[1]) ||
        (out_shape_shape != shapes_element_shape)) {
        MS_EXCEPTION(mindspore::ValueError) << "indics or shape rank is not fit. The No.0 indice shape rank is " << 
        out_indics_shape[1] << "dense shape rank is " << out_shape_shape << "The No." << i << "indics number is " << 
        indics_element_shape[1] << "dense shape rank is " << shapes_element_shape << "."; 
      }
      if(indics_element_shape[0] != values_element_shape[0]) {
        MS_EXCEPTION(mindspore::ValueError) << "The No." << i << 
        "indics element number is not equal with values element number. Indics number is " << 
        indics_element_shape[0] << "but values is " << values_element_shape[0] << ".";
      }
      //unknow shape handle
      if(indics_element_shape[0] == -1) {
        out_indics_shape[0] = -1;
        out_values_shape[0] = -1;
	break;
      }
    }                                                               
  }
  std::vector<abstract::ShapePtr> out_shape = {};
  out_shape.push_back(std::make_shared<mindspore::abstract::Shape>(out_indics_shape));
  out_shape.push_back(std::make_shared<mindspore::abstract::Shape>(out_values_shape));
  out_shape.push_back(std::make_shared<mindspore::abstract::Shape>(out_shape_shape));
  return out_shape;
}

AbstractBasePtr SparseConcatInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);       
  const auto prim_name = primitive->name(); 
  for(auto item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  const int64_t kInputNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, prim_name);
  auto infer_types = SparseConcatInferType(primitive, input_args);
  auto infer_shapes = SparseConcatInferShape(primitive, input_args);
  auto out_indics_abstract = abstract::MakeAbstract(infer_shapes[0], infer_types[0]);
  auto out_values_abstract = abstract::MakeAbstract(infer_shapes[1], infer_types[1]);
  auto out_shape_abstract = abstract::MakeAbstract(infer_shapes[2], infer_types[2]);

  AbstractBasePtrList ret = {out_indics_abstract, out_values_abstract, out_shape_abstract};
  return std::make_shared<AbstractTuple>(ret);
}

void SparseConcat::set_expand_nonconcat_dim(const bool &expand_nonconcat_dim) {
  (void)this->AddAttr(kExpandNonconcatDim, api::MakeValue(expand_nonconcat_dim));
}

bool SparseConcat::get_expand_nonconcat_dim() const {
  auto value_ptr = GetAttr(kExpandNonconcatDim);
  return GetValue<bool> (value_ptr);
}

MIND_API_OPERATOR_IMPL(SparseConcat, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(SparseConcat, prim::kPrimSparseConcat, SparseConcatInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
