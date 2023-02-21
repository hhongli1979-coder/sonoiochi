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
#include "pipeline/pynative/composite/composite_irbuilder.h"
#include "include/common/utils/utils.h"
#include "ir/anf.h"
#include "pipeline/pynative/grad/bprop_expander/grad_ops/common_utils.h"
#include "utils/check_convert_utils.h"
#include "pipeline/pynative/composite/common_utils.h"
#include "frontend/operator/graph_bprop/utils.h"

namespace mindspore::expander::composite {
REG_COMPOSITE_BUILDER("ReduceLogSumExp").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  MS_LOG(ERROR) << "Emit ReduceLogSumExp";
  auto input_x = ib->GetInput(kIndex0);
  auto axis = ib->GetInput(kIndex1);
  auto keep_dims = ib->GetAttr("keep_dims");
  const char *ret = getenv("EXPAND_NUM");
  auto expand_num = ret != nullptr ? std::string(ret) : std::string();
  auto x_max = ib->Emit(kReduceMaxOpName, {input_x, axis}, {{"keep_dims", keep_dims}});
  if (expand_num == "1") {
    return {x_max};
  }
  
  if (expand_num == "2") {
    auto fp_32_in = ib->Cast(input_x, kFloat32);
    auto sub = ib->Sub(fp_32_in, x_max);
    return {sub};
  }
  auto sub = ib->Sub(input_x, x_max);

  auto exp = ib->Exp(sub);
  if (expand_num == "3") {
    return {exp};
  }
  auto sumexp = ib->Emit(kReduceSumOpName, {exp, axis}, {{"keep_dims", keep_dims}});
  if (expand_num == "4") {
    return {sumexp};
  }
  auto logsumexp = ib->Log(sumexp);
  if (expand_num == "5") {
    return {logsumexp};
  }
  auto res = ib->Add(logsumexp, x_max);
  return {res};
});

REG_COMPOSITE_BUILDER("IntToIndex").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto index_value = ib->GetInput(kIndex0)->get()->abstract()->BuildValue();
  std::vector<int64_t> index_vector;
  if (index_value->isa<tensor::Tensor>()) {
    index_vector = CheckAndConvertUtils::CheckTensorIntValue("Index value", index_value, "Index");
  } else {
    index_vector = CheckAndConvertUtils::CheckIntOrTupleInt("Index value", index_value, "Index");
  }
  MS_EXCEPTION_IF_CHECK_FAIL(index_vector.size() == 1, "GetIndexFail");
  auto int_i = index_vector[0];
  MS_LOG(ERROR) << "index = " << int_i;
  auto data = ib->GetInput(kIndex1);
  auto shape = ib->GetShape(data);

  MS_LOG(ERROR) << "shape = " << shape;
  auto dim_size = shape[0];
  auto mod_i = int_i % dim_size;
  MS_LOG(ERROR) << "mod_i = " << mod_i << " int_i = " << int_i << " dim_size = " << dim_size;
  if (shape.size() == 1) {
    return {ib->Fill(mod_i, {1, 1}, TypeId::kNumberTypeInt64)};
  }
  NodePtrList mesh;
  auto ndim = shape.size() - 1;
  std::vector<ShapeVector> shapes;
  size_t max_len = 0;
  const char *ret = getenv("EXPAND_NUM");
  auto expand_num = ret != nullptr ? std::string(ret) : std::string();
  for (size_t j = 1; j < shape.size(); ++j) {
    auto size = shape[j];
    auto grid = ib->Tensor(bprop::Range(size), kInt64);
    ShapeVector new_shape;
    for (size_t t = 0; t < ndim; ++t) {
      if (j - 1 == t) {
        new_shape.push_back(size);
      } else {
        new_shape.push_back(1);
      }
    }
    MS_LOG(ERROR) << "j = " << j << " new shape = " << new_shape;
    auto reshape = ib->Reshape(grid, new_shape);
    mesh.push_back(reshape);
    shapes.push_back(new_shape);
    max_len = std::max<size_t>(max_len, new_shape.size());
  }
  auto shape_out = InferOutShape(max_len, shapes);
  MS_LOG(ERROR) << "Start to broacast to " << shape_out;
  NodePtrList mesh_arrays;
  for (auto arr : mesh) {
    MS_LOG(ERROR) << "Src shape " << ib->GetShape(arr) << " arr " << arr->get()->DebugString();
    mesh_arrays.push_back(ib->BroadcastTo(arr, shape_out));
  }
  auto mesh_tuple = ib->MakeTuple(mesh_arrays);
  if (expand_num == "4") {
    return {mesh_tuple};
  }
  auto index = ib->Emit("Stack", {mesh_tuple}, {{"axis", MakeValue<int64_t>(-1)}});
  if (expand_num == "5") {
    return {index};
  }
  auto index_shape = ib->GetShape(index);
  ShapeVector fill_shape;
  for (size_t i = 0; i < index_shape.size(); ++i) {
    if (i == index_shape.size() - 1) {
      fill_shape.push_back(1);
    } else {
      fill_shape.push_back(index_shape[i]);
    }
  }
  auto filled = ib->Fill(mod_i, fill_shape, TypeId::kNumberTypeInt64);
  auto output = ib->Concat({filled, index}, -1);
  return {output};
});

REG_COMPOSITE_BUILDER("TensorSetItemByEllipsis").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto data = ib->GetInput(kIndex0);
  auto value = ib->GetInput(kIndex1);
  return {TensorSetItemByEllipsis(ib, data, value)};
});

REG_COMPOSITE_BUILDER("TensorSetItemBySlice").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto data = ib->GetInput(kIndex0);
  auto index = ib->GetInput(kIndex1);
  auto value = ib->GetInput(kIndex2);
  auto index_value = index->get()->abstract()->BuildValue(); 
  std::vector<int64_t> index_vector;
  if (!index_value->isa<ValueTuple>()) {
    MS_LOG(EXCEPTION) << "Slice index must be a tuple";
  }
  MS_LOG(ERROR) << "CheckTupleInt";
  index_vector = CheckAndConvertUtils::CheckTupleInt("Index value", index_value, "Index");
  if (index_vector.size() != 3) {
    MS_LOG(EXCEPTION) << "Slice index must be (start, stop, step).";
  }
  return {TensorSetItemBySlice(ib, data, index_vector, value)};
});

REG_COMPOSITE_BUILDER("TensorSetItemByTensor").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto data = ib->GetInput(kIndex0);
  auto index = ib->GetInput(kIndex1);
  auto value = ib->GetInput(kIndex2);
  auto index_value = index->get()->abstract()->BuildValue(); 
  std::vector<int64_t> index_vector;
  MS_LOG(ERROR) << "index value abs " << index->get()->abstract();
  NodePtr index_tensor;
  if (index->get()->abstract()->isa<abstract::AbstractTensor>()) {
    MS_LOG(ERROR)<<"Tensor!";
    index_tensor = index;
    return {TensorSetItemByTensor(ib, data, index, value)};
  } else {
    MS_LOG(EXCEPTION) << "Not support index type : " << index->get()->abstract();
  }
});

REG_COMPOSITE_BUILDER("TensorSetItem").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto data = ib->GetInput(kIndex0);
  auto index = ib->GetInput(kIndex1);
  auto value = ib->GetInput(kIndex2);
  auto index_value = index->get()->abstract()->BuildValue(); 
  std::vector<int64_t> index_vector;
  MS_LOG(ERROR) << "index value abs " << index->get()->abstract();
  NodePtr index_tensor;

  if (index_value->isa<BoolImm>()) {
    auto bool_index = GetValue<bool>(index_value);
    return {TensorSetItemByBool(ib, data, bool_index, value)};
  } else if (index_value->isa<Int64Imm>() || index_value->isa<Int32Imm>()) {
    index_vector = CheckAndConvertUtils::CheckIntOrTupleInt("Index value", index_value, "Index");
    MS_EXCEPTION_IF_CHECK_FAIL(index_vector.size() == 1, "GetIndexFail");
    return {TensorSetItemByNumber(ib, data, index_vector[0], value)};
  // } else if (index_value->isa<ValueTuple>()) {
  } else if (index->get()->abstract()->isa<abstract::AbstractTuple>()) {
    MS_LOG(ERROR) << "CheckTupleInt";
    auto value_tuple = index->get()->abstract()->cast<abstract::AbstractTuplePtr>();
    auto fg = graph_bprop::NewGraph(value_tuple->elements());
    const auto &parameters = fg->parameters();
    // if (auto cnode = index->get()->cast<CNodePtr>()) {
    //   std::cout << "CNODE!\n";
    //   NodePtrList tuple_index;
    //   tuple_index.reserve(cnode->size());
    //   (void)std::transform(cnode->inputs().cbegin() + 1, cnode->inputs().cend(), std::back_inserter(tuple_index),
    //                         [ib](const AnfNodePtr &no) { return std::make_shared<Node>(no, ib); });
    //   return {TensorSetItemByTuple(ib, data, tuple_index, value)};
    // }

    std::cout << index->get()->ToString() << "\n";
    NodePtrList tuple_index;
    for (auto p : parameters) {
      tuple_index.push_back(std::make_shared<Node>(p, ib));
    }
    return {TensorSetItemByTuple(ib, data, tuple_index, value)};

    // for (size_t i = 0; i < value_tuple->size(); ++i) {
      // tuple_index.push_back(ib->TupleGetItem(index, i));

    for (auto v : value_tuple->elements()) {
      // if (v->isa<abstract::AbstractTensor>()) {
      //   auto tv = v->cast<abstract::AbstractTensorPtr>();
      //   tuple_index.push_back(ib->EmitValue(tv->BuildValue()));
      // }
      tuple_index.push_back(ib->EmitValue(v->GetValueTrack()));
      // auto i = v->GetValueTrack();
      MS_LOG(ERROR) << "Push back " << tuple_index.back()->get()->ToString();
    }
    return {TensorSetItemByTuple(ib, data, tuple_index, value)};
  } else if (index->get()->abstract()->isa<abstract::AbstractTensor>()) {
    MS_LOG(ERROR)<<"Tensor!";
    index_tensor = index;
    return {TensorSetItemByTensor(ib, data, index, value)};
  } else {
    MS_LOG(EXCEPTION) << "Not support index type : " << index->get()->abstract();
  }
});

REG_COMPOSITE_BUILDER("TensorGetItem").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto data = ib->GetInput(kIndex0);
  auto index= ib->GetInput(kIndex1);
  auto data_shape=ib->GetShape(data);
  if(data_shape.size()<1||data_shape.size()>8){
    MS_LOG(EXCEPTION) << "Wrong data dim";
  }

  auto zero = MakeValue<int64_t>(0);
  auto one = MakeValue<int64_t>(1);
  
  
  int64_t begin_mask=0;
  int64_t end_mask=0;
  std::vector<int64_t>begin_strides;
  std::vector<int64_t>end_strides;
  std::vector<int64_t>step_strides;


  auto index_value = index->get()->abstract()->BuildValue(); 
  std::vector<int64_t> index_value_vector;
  // if (index_value->isa<tensor::Tensor>()) {
  //   index_value_vector = CheckAndConvertUtils::CheckTensorIntValue("Index value", index_value, "Index");
  if (index_value->isa<Int64Imm>() || index_value->isa<Int32Imm>()) {
    MS_LOG(ERROR)<<"Tensor get item int";
   index_value_vector = CheckAndConvertUtils::CheckIntOrTupleInt("Index value", index_value, "Index");
    int64_t number=index_value_vector[0];
    if(number>=data_shape[0]||number<-data_shape[0]){
      MS_LOG(EXCEPTION) << "Wrong data index";
    }
    number=number<0?number+data_shape[0]:number;
    begin_strides={number};
    end_strides={number+1};
    step_strides={1};
    for(size_t i=1;i<data_shape.size();i++){
    begin_strides.push_back(0);
    end_strides.push_back(data_shape[i]);
    step_strides.push_back(1);
    }
    for(size_t i=2;i<8;i++){
    begin_mask+= pow(2,i);
    end_mask+= pow(2,i);
    }
    auto res=ib-> Emit(prim::kStridedSlice, {data, ib->Value(begin_strides), ib->Value(end_strides), ib->Value(step_strides)},
              {{kAttrBeginMask, MakeValue(begin_mask)},
               {kAttrEndMask, MakeValue(end_mask)},
               {kAttrEllipsisMask, zero},
               {kAttrNewAxisMask, zero},
               {kAttrShrinkAxisMask, one}});
    return {res};
  } 
  else if(index_value->isa<ValueTuple>()){
    MS_LOG(ERROR)<<"Tensor get item tuple";
    index_value_vector = CheckAndConvertUtils::CheckTupleInt("Index value", index_value, "Index");
    int64_t shrink_axis=0;
    int64_t index_count=0;
    size_t data_dim=data_shape.size();
    size_t tuple_index_len=index_value_vector.size();
    for(auto i:index_value_vector){
      MS_LOG(ERROR)<<"index value "<<i;
    }
    for(size_t i=0;i<data_dim;i++){
      if(i>=tuple_index_len)break;
      begin_strides.push_back(index_value_vector[i]);
      end_strides.push_back(index_value_vector[i]+1);
      step_strides.push_back(1);
      shrink_axis+=pow(2,index_count);
      index_count++;
    }
     for(size_t i=tuple_index_len;i<data_dim;i++){
 
    begin_mask+= pow(2,i);
    end_mask+= pow(2,i);
    }
    auto res=ib-> Emit(prim::kStridedSlice, {data, ib->Value(begin_strides), ib->Value(end_strides), ib->Value(step_strides)},
              {{kAttrBeginMask, MakeValue(begin_mask)},
                {kAttrEndMask, MakeValue(end_mask)},
               {kAttrEllipsisMask, zero},
                {kAttrNewAxisMask, zero},
               {kAttrShrinkAxisMask, MakeValue(shrink_axis)}});
     return {res};
    // for slice
    // int64_t begin=index_value_vector[0];
    // int64_t stop=index_value_vector[1];
    // int64_t step=index_value_vector[2];
    // begin_mask=index_value_vector[3];
    // end_mask=index_value_vector[4];
    // begin_strides={begin};
    // end_strides={stop};
    // step_strides={step};
    // for(size_t i=1;i<data_shape.size();i++){
    // begin_strides.push_back(0);
    // end_strides.push_back(data_shape[i]);
    // step_strides.push_back(1);
    // begin_mask+= pow(2,i);
    // end_mask+= pow(2,i);
    // }
    // auto res=ib-> Emit(prim::kStridedSlice, {data, ib->Value(begin_strides), ib->Value(end_strides), ib->Value(step_strides)},
    //           {{kAttrBeginMask, MakeValue(begin_mask)},
    //            {kAttrEndMask, MakeValue(end_mask)},
    //            {kAttrEllipsisMask, zero},
    //            {kAttrNewAxisMask, zero},
    //            {kAttrShrinkAxisMask, zero}});
    // return {res};
  }else{
    MS_LOG(EXCEPTION)<<"Tensor get item don't support this index type:"<<index->get()->ToString();
  }
});

REG_COMPOSITE_BUILDER("Dense").SetBody([](const CompositeIRBuilder *ib) -> NodePtrList {
  auto x = ib->GetInput(kIndex0);
  auto weight = ib->GetInput(kIndex1);
  auto has_bias = GetValue<bool>(ib->GetAttr("has_bias"));
  auto x_shape = ib->GetShape(x);
  if (x_shape.size() < 2) {
    MS_LOG(EXCEPTION) << "For 'Dense', dimension of 'x' should not be less than 2, but got " << x_shape.size();
  }
  if (x_shape.size() != 2) {
    ShapeVector new_shape{-1, x_shape[x_shape.size() - 1]};
    x = ib->Reshape(x, new_shape);
  }
  x = ib->MatMul(x, weight, false, true);
  if (has_bias) {
    auto bias = ib->GetInput(kIndex2);
    x = ib->Add(x, bias);
  }
  auto activation_flag = GetValue<bool>(ib->GetAttr("activation_flag"));
  if (activation_flag) {
    auto activation = GetValue<std::string>(ib->GetAttr("activation"));
    if (activation_name_map.find(activation) != activation_name_map.end()) {
      auto activation_name = activation_name_map.at(activation);
      if (activation_attr_map.find(activation_name) != activation_attr_map.end()) {
        x = ib->Emit(activation_name, {x}, activation_attr_map.at(activation_name));
      } else {
        x = ib->Emit(activation, {x});
      }
    }
  }
  if (x_shape.size() != 2) {
    ShapeVector out_shape;
    for (size_t i = 0; i < x_shape.size() - 1; ++i) {
      out_shape.push_back(x_shape[i]);
    }
    out_shape.push_back(-1);
    x = ib->Reshape(x, out_shape);
  }
  return {x};
});

}  // namespace mindspore::expander::composite
