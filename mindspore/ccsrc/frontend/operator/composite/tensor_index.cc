/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "frontend/operator/composite/tensor_index.h"
#include <algorithm>
#include <vector>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "frontend/operator/cc_implementations.h"
#include "ir/anf.h"
#include "frontend/optimizer/opt.h"
#include "ops/op_name.h"
#include "mindspore/core/ops/structure_ops.h"
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/sequence_ops.h"
#include "mindspore/core/ops/framework_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "mindspore/core/ops/arithmetic_ops.h"

namespace mindspore {
// namespace to support composite operators definition
namespace prim {
constexpr int64_t kZeroAnfValue = 0;
constexpr int64_t kOneAnfValue = 1;

static abstract::AbstractTuplePtr VectorToTuple(const std::vector<int64_t> &nums) {
  abstract::AbstractBasePtrList elems;
  std::transform(nums.begin(), nums.end(), std::back_inserter(elems),
                 [](int64_t num) { return std::make_shared<abstract::AbstractScalar>(num); });
  return std::make_shared<abstract::AbstractTuple>(elems);
}

static inline bool IsAnyValue(const AbstractBasePtr &abs) {
  MS_EXCEPTION_IF_NULL(abs);
  return abs->BuildValue() == kValueAny;
}

IndexHandleLevel TensorIndex::PreHandleIndex(const AbstractBasePtr &data, const abstract::AbstractSlicePtr &abs_slice) {
  ShapeMap shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(data->BuildShape());
  auto input_shape = shape_map[kShape];
  data_shape_ = input_shape;
  if (data_shape_.empty()) {
    MS_EXCEPTION(TypeError) << "Cannot iterate over a scalar tensor.";
  }
  if (!IsDynamic(data_shape_) && !IsAnyValue(abs_slice->start()) && !IsAnyValue(abs_slice->stop()) &&
      !IsAnyValue(abs_slice->step())) {
    return IndexHandleLevel::kHandleByConstFold;
  }
  MS_LOG(DEBUG) << "The slice index is dynamic.";
  return IndexHandleLevel::kHandleByFunc;
}

IndexHandleLevel TensorIndex::PreHandleIndex(const AbstractBasePtr &data, const abstract::AbstractTuplePtr &tuple_abs) {
  ShapeMap shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(data->BuildShape());
  auto input_shape = shape_map[kShape];
  data_shape_ = input_shape;
  if (!IsDynamic(data_shape_) && !IsAnyValue(tuple_abs)) {
    MS_LOG(DEBUG) << "The tuple index is constant.";
    return IndexHandleLevel::kHandleByConstFold;
  }
  MS_LOG(DEBUG) << "The tuple index is dynamic.";
  return IndexHandleLevel::kHandleByFunc;
}

// Handle slice by cpu ops kPrimNormalizeSlice
AnfNodePtrList TensorIndex::NormalizeSlice(const AbstractBasePtrList &slice_info_abs, const AnfNodePtr &shape_node,
                                           const AnfNodePtr &index_node) {
  std::vector<string> slice_str = {kSliceStart, kSliceStop, kSliceStep};
  AnfNodePtrList slice_nodes;
  (void)std::transform(
    slice_info_abs.begin(), slice_info_abs.end(), slice_str.begin(), std::back_inserter(slice_nodes),
    [this, &index_node](const AbstractBasePtr &slice_abs, const string &str) -> AnfNodePtr {
      if (IsAnyValue(slice_abs)) {
        return res_graph_->NewCNode({NewValueNode(prim::kPrimSliceGetItem), index_node, NewValueNode(str)});
      }
      if (slice_abs->isa<abstract::AbstractNone>()) {
        return NewValueNode(kZeroAnfValue);
      }
      Slice::CheckSliceType(slice_abs);
      return NewValueNode(GetValue<int64_t>(slice_abs->BuildValue()));
    });

  std::vector<int64_t> init_by_none_node_args = {0, 0, 0};

  for (size_t i = 0; i < slice_info_abs.size(); i++) {
    if (slice_info_abs[i]->isa<abstract::AbstractNone>()) {
      init_by_none_node_args[i] = kOneAnfValue;
    }
  }
  const tensor::TensorPtr init_by_none_tensor = std::make_shared<tensor::Tensor>(
    kNumberTypeInt64, ShapeVector{3}, init_by_none_node_args.data(), sizeof(int64_t) * init_by_none_node_args.size());
  auto init_by_none_node = NewValueNode(init_by_none_tensor->ToAbstract()->BuildValue());
  constexpr size_t kStart = 0;
  constexpr size_t kStop = 1;
  constexpr size_t kStep = 2;
  return AnfNodePtrList{shape_node, init_by_none_node, slice_nodes[kStart], slice_nodes[kStop], slice_nodes[kStep]};
}

AnfNodePtr TensorIndex::NormalizeSliceInfo(const AnfNodePtr &data_node, const AnfNodePtr &index_node,
                                           const IndexHandleLevel &index_handle_level,
                                           const abstract::AbstractSlicePtr &abs_slice_ptr, bool *empty,
                                           const AnfNodePtr &dim_axis_node) {
  auto start_abs = abs_slice_ptr->start();
  auto stop_abs = abs_slice_ptr->stop();
  auto step_abs = abs_slice_ptr->step();
  if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
    size_t dim_axis = LongToSize(GetValue<int64_t>(GetValueNode(dim_axis_node)));
    if (dim_axis >= data_shape_.size()) {
      MS_EXCEPTION(IndexError) << "Index size out of data dims.";
    }
    std::shared_ptr<Slice> slice_ptr = std::make_shared<Slice>(start_abs, stop_abs, step_abs, data_shape_[dim_axis]);
    if ((slice_ptr->start() - slice_ptr->stop()) * slice_ptr->step() >= 0) {
      *empty = true;
      return data_node;
    }
    abstract::AbstractTuplePtr slice_info_abs =
      VectorToTuple({slice_ptr->start(), slice_ptr->stop(), slice_ptr->step()});
    return NewValueNode(slice_info_abs->BuildValue());
  }
  AnfNodePtr shape_node = NewCNode({NewValueNode(prim::kPrimShape), data_node}, res_graph_);
  AnfNodePtrList stride_slice{NewValueNode(prim::kPrimNormalizeSlice)};
  auto stride_slice_input = NormalizeSlice({start_abs, stop_abs, step_abs}, shape_node, index_node);
  stride_slice.insert(stride_slice.end(), stride_slice_input.begin(), stride_slice_input.end());
  stride_slice.emplace_back(dim_axis_node);
  return res_graph_->NewCNode(stride_slice);
}

void TensorIndexGetitem::GetItemBySlice(const AnfNodePtr &data_node, const AnfNodePtr &index_node,
                                        const AbstractBasePtr &data, const abstract::AbstractSlicePtr &abs_slice_ptr) {
  IndexHandleLevel index_handle_level = PreHandleIndex(data, abs_slice_ptr);
  bool is_empty_slice = false;
  AnfNodePtr normalized_slice_node = NormalizeSliceInfo(data_node, index_node, index_handle_level, abs_slice_ptr,
                                                        &is_empty_slice, NewValueNode(static_cast<int64_t>(0)));
  if (is_empty_slice) {
    ShapeVector empty_slice = data_shape_;
    empty_slice[0] = 0;
    const tensor::TensorPtr &slice_tensor = std::make_shared<tensor::Tensor>(kNumberTypeInt64, empty_slice);
    return res_graph_->set_output(NewValueNode(slice_tensor->ToAbstract()->BuildValue()));
  }
  AnfNodePtrList slice_nodes;
  // slice_info:{start, stop, step}
  const size_t slice_info_size = 3;
  if (normalized_slice_node->isa<ValueNode>()) {
    size_t data_dim = data_shape_.size();
    std::vector<int64_t> start_strides(data_dim, 0);
    std::vector<int64_t> stop_strides = data_shape_;
    std::vector<int64_t> step_strides(data_dim, 1);
    auto slice_info = GetValue<std::vector<int64_t>>(GetValueNode(normalized_slice_node));
    start_strides[0] = slice_info[kIndex0];
    stop_strides[0] = slice_info[kIndex1];
    step_strides[0] = slice_info[kIndex2];
    auto slice_infos = std::vector<AbstractBasePtr>{VectorToTuple(start_strides), VectorToTuple(stop_strides),
                                                    VectorToTuple(step_strides)};
    std::transform(slice_infos.begin(), slice_infos.end(), std::back_inserter(slice_nodes),
                   [](const AbstractBasePtr &slice_info) { return NewValueNode(slice_info->BuildValue()); });
  } else {
    for (size_t i = 0; i < slice_info_size; i++) {
      slice_nodes.emplace_back(res_graph_->NewCNode(
        {NewValueNode(prim::kPrimTupleGetItem), normalized_slice_node, NewValueNode(SizeToLong(i))}));
    }
  }

  auto prim = std::make_shared<Primitive>(kPrimStridedSlice->name());
  const std::vector<std::string> &input_names = {"x", "begin", "end", "strides"};
  const std::vector<std::string> &output_names = {"output"};
  prim->SetAttrs({{ops::kBeginMask, MakeValue(kZeroAnfValue)},
                  {ops::kEndMask, MakeValue(kZeroAnfValue)},
                  {ops::kEllipsisMask, MakeValue(kZeroAnfValue)},
                  {ops::kNewAxisMask, MakeValue(kZeroAnfValue)},
                  {ops::kShrinkAxisMask, MakeValue(kZeroAnfValue)},
                  {kAttrInputNames, MakeValue(input_names)},
                  {kAttrOutputNames, MakeValue(output_names)}});
  ValueNodePtr strided_slice_vnode = NewValueNode(prim);
  (void)slice_nodes.insert(slice_nodes.begin(), {strided_slice_vnode, data_node});
  res_graph_->set_output(res_graph_->NewCNode(slice_nodes));
}

FuncGraphPtr TensorIndexGetitem::GenerateFuncGraph(const AbstractBasePtrList &args_abs_list) {
  size_t arg_length = args_abs_list.size();
  const size_t min_args_size = 2;
  if (arg_length != min_args_size) {
    MS_LOG(EXCEPTION) << "The TensorIndexGetitem operator requires arguments, but got " << arg_length << ".";
  }
  res_graph_ = std::make_shared<FuncGraph>();
  res_graph_->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  res_graph_->debug_info()->set_name("TensorIndexGetitem");
  AnfNodePtr data_node = res_graph_->add_parameter();
  AnfNodePtr index_node = res_graph_->add_parameter();
  if (args_abs_list[1]->isa<abstract::AbstractSlice>()) {
    (void)GetItemBySlice(data_node, index_node, args_abs_list[0], dyn_cast<abstract::AbstractSlice>(args_abs_list[1]));
  }
  if (args_abs_list[1]->isa<abstract::AbstractTuple>()) {
    (void)GetItemByTuple(data_node, index_node, args_abs_list[0], dyn_cast<abstract::AbstractTuple>(args_abs_list[1]));
  }
  return res_graph_;
}

template <typename T>
static bool CheckTypeIsInstance(const T &type, const std::vector<T> &target_types) {
  return std::any_of(target_types.begin(), target_types.end(),
                     [&type](const auto &target_type) { return target_type == type; });
}

static std::vector<int64_t> GetTupleIndexType(const abstract::AbstractTuplePtr &tuple_abs_ptr, bool *has_ellipsis,
                                              size_t *ellipsis_position, size_t *not_ellipsis_position_cnt,
                                              size_t *expand_dims_cnt, std::vector<int64_t> *bool_tensor_range,
                                              int64_t *expand_mask) {
  std::vector<int64_t> tuple_index_types;
  std::bitset<8> expand_bit;

  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    if (CheckTypeIsInstance<TypeId>(index_abs->BuildType()->type_id(),
                                    {kNumberTypeInt, kNumberTypeInt8, kNumberTypeInt16, kNumberTypeInt32,
                                     kNumberTypeInt64, kObjectTypeList, kObjectTypeTuple, kNumberTypeBool})) {
      tuple_index_types.emplace_back(kObjectTypeTensorType);
      bool_tensor_range->emplace_back(-1);
      *not_ellipsis_position_cnt += 1;
    } else if (index_abs->BuildType()->type_id() == kObjectTypeSlice ||
               index_abs->BuildType()->type_id() == kMetaTypeNone) {
      tuple_index_types.emplace_back(kObjectTypeSlice);
      *not_ellipsis_position_cnt += 1;
      bool_tensor_range->emplace_back(-1);
    } else if (index_abs->BuildType()->type_id() == kMetaTypeEllipsis) {
      if (*has_ellipsis) {
        MS_EXCEPTION(IndexError) << "An index can only have a single ellipsis('...')";
      }
      *ellipsis_position = i;
      *has_ellipsis = true;
      tuple_index_types.emplace_back(kMetaTypeEllipsis);
      bool_tensor_range->emplace_back(-1);
    } else if (index_abs->BuildType()->type_id() == kObjectTypeTensorType) {
      auto tensor_abs = dyn_cast<abstract::AbstractTensor>(index_abs);
      if (tensor_abs->element()->BuildType()->type_id() == kNumberTypeBool) {
        auto tensor_shape = tensor_abs->BuildShape()->cast<abstract::ShapePtr>()->shape();
        if (IsDynamicRank(tensor_shape)) {
          MS_EXCEPTION(ValueError) << "Dynamic rank bool tensor in tuple index is not supported!";
        }
        bool_tensor_range->emplace_back(1);
        for (size_t j = 0; j < tensor_shape.size(); j++) {
          tuple_index_types.emplace_back(kObjectTypeTensorType);
          *not_ellipsis_position_cnt += 1;
        }
        for (size_t j = 0; j < tensor_shape.size() - 1; j++) {
          bool_tensor_range->emplace_back(0);
        }
      } else {
        tuple_index_types.emplace_back(kObjectTypeTensorType);
        *not_ellipsis_position_cnt += 1;
        bool_tensor_range->emplace_back(-1);
      }
    }
    if (CheckTypeIsInstance<TypeId>(index_abs->BuildType()->type_id(), {kNumberTypeBool, kMetaTypeNone})) {
      *expand_dims_cnt += 1;
      expand_bit[i] = 1;
    }
  }
  auto ori_size = tuple_index_types.size();
  for (size_t i = ori_size; i < 8; i++) {
    tuple_index_types.emplace_back(kTypeUnknown);
    bool_tensor_range->emplace_back(-1);
  }
  *expand_mask = SizeToLong(expand_bit.to_ulong());
  return tuple_index_types;
}

AnfNodePtr TensorIndex::IntIndexToTensor(const AnfNodePtr &data_node, const std::vector<int64_t> &tuple_index_types,
                                         const AbstractBasePtr &int_index_abs, size_t dim_index,
                                         int64_t expand_dims_mask) {
  AnfNodePtr index_node = NewValueNode(int_index_abs->BuildValue());
  auto prim = std::make_shared<Primitive>(kPrimNormalizeTupleIndex->name());
  prim->SetAttrs({{ops::kOriginIndexType, MakeValue(ops::kIntIndex)},
                  {ops::kTupleIndexTypes, MakeValue(tuple_index_types)},
                  {ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))},
                  {ops::kExpandDimsMask, MakeValue(expand_dims_mask)}});
  auto normalize_index_node = NewValueNode(prim);
  if (int_index_abs->BuildType()->type_id() != kNumberTypeInt64) {
    index_node = res_graph_->NewCNode({NewValueNode(kPrimScalarCast), index_node, NewValueNode(kInt64)});
  }
  auto new_int_index_node = res_graph_->NewCNode({normalize_index_node, data_node, index_node});
  return new_int_index_node;
}

AnfNodePtr TensorIndex::SequenceIndexToTensor(const AnfNodePtr &data_node,
                                              const std::vector<int64_t> &tuple_index_types,
                                              const AbstractBasePtr &sequence_index_abs, size_t dim_index) {
  auto prim = std::make_shared<Primitive>(kPrimNormalizeTupleIndex->name());
  AnfNodePtr index_node = NewValueNode(sequence_index_abs->BuildValue());

  auto list_index_val_abs = sequence_index_abs->cast<abstract::AbstractSequencePtr>();
  // Handle bool list index
  const AbstractBasePtrList &list_index_val_ele = list_index_val_abs->elements();
  if (std::all_of(list_index_val_ele.begin(), list_index_val_ele.end(),
                  [](const AbstractBasePtr &x) { return x->BuildType()->type_id() == kNumberTypeBool; })) {
    prim->SetAttrs({{ops::kOriginIndexType, MakeValue(ops::kBoolSequenceIndex)},
                    {ops::kTupleIndexTypes, MakeValue(tuple_index_types)},
                    {ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))}});
  } else {
    if (std::any_of(list_index_val_ele.begin(), list_index_val_ele.end(),
                    [](const AbstractBasePtr &x) { return x->BuildType()->type_id() != kNumberTypeInt64; })) {
      AnfNodePtrList new_sequence_index_node_inputs = {NewValueNode(prim::kPrimMakeTuple)};
      std::transform(
        list_index_val_ele.begin(), list_index_val_ele.end(), std::back_inserter(new_sequence_index_node_inputs),
        [this](const AbstractBasePtr &x) -> AnfNodePtr {
          auto ele_type_id = x->BuildType()->type_id();
          if (!CheckTypeIsInstance<TypeId>(ele_type_id, {kNumberTypeInt8, kNumberTypeInt16, kNumberTypeInt32,
                                                         kNumberTypeInt64, kNumberTypeBool})) {
            MS_EXCEPTION(IndexError) << "Only integers, slices (`:`), ellipsis (`...`), numpy.newaxis "
                                        "(`None`) and integer or boolean arrays are valid indices.";
          }
          if (ele_type_id != kNumberTypeInt64) {
            return res_graph_->NewCNode(
              {NewValueNode(kPrimScalarCast), NewValueNode(x->BuildValue()), NewValueNode(kInt64)});
          }
          return NewValueNode(x->BuildValue());
        });
      index_node = res_graph_->NewCNode(new_sequence_index_node_inputs);
    }
    prim->SetAttrs({{ops::kOriginIndexType, MakeValue(ops::kSequenceIndex)},
                    {ops::kTupleIndexTypes, MakeValue(tuple_index_types)},
                    {ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))}});
  }
  auto normalize_index_node = NewValueNode(prim);
  return res_graph_->NewCNode({normalize_index_node, data_node, index_node});
}

static size_t NormalizeDimIndex(const size_t data_dims, size_t dim_index,
                                const std::vector<int64_t> &tuple_index_types) {
  size_t ellipse_position = 0;
  size_t not_ellipse_occupy_dims = 0;
  bool has_ellipsis = false;
  for (size_t i = 0; i < 8; i++) {
    if (tuple_index_types[i] == kMetaTypeEllipsis) {
      ellipse_position = i;
      has_ellipsis = true;
    } else if (tuple_index_types[i] != kTypeUnknown) {
      not_ellipse_occupy_dims += 1;
    }
  }
  size_t ellipse_occupy_dims = data_dims - not_ellipse_occupy_dims;
  if (!has_ellipsis || ellipse_occupy_dims == 0 || dim_index < ellipse_position) {
    return dim_index;
  }
  return ellipse_occupy_dims + dim_index - 1;
}

AnfNodePtr TensorIndex::SliceIndexToTensor(const AnfNodePtr &data_node, const AnfNodePtr &data_shape_node,
                                           const std::vector<int64_t> &tuple_index_types,
                                           const AnfNodePtr &slice_index_node,
                                           const abstract::AbstractSlicePtr &slice_abs, const size_t dim_index,
                                           const IndexHandleLevel index_handle_level) {
  //  auto normalize_dim_index_node = NewValueNode(SizeToLong(dim_index));
  AnfNodePtr new_normalized_slice_index_node;
  auto start_abs = slice_abs->start();
  auto stop_abs = slice_abs->stop();
  auto step_abs = slice_abs->step();
  if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
    auto new_dim_index = NormalizeDimIndex(data_shape_.size(), dim_index, tuple_index_types);
    if (new_dim_index >= data_shape_.size()) {
      MS_EXCEPTION(IndexError) << "Index size out of data dims.";
    }
    std::shared_ptr<Slice> slice_ptr =
      std::make_shared<Slice>(start_abs, stop_abs, step_abs, data_shape_[new_dim_index]);
    if ((slice_ptr->start() - slice_ptr->stop()) * slice_ptr->step() >= 0) {
      MS_EXCEPTION(IndexError) << "The slice in tuple index can't be empty.";
    }
    int64_t start = slice_ptr->start();
    int64_t stop = slice_ptr->stop();
    int64_t step = slice_ptr->step();
    std::vector<int64_t> indices;
    for (int64_t i = start; i < stop; i += step) {
      indices.emplace_back(i);
    }
    ShapeVector indices_shp({static_cast<int64_t>(indices.size()), 1});
    auto shp_buf_size = sizeof(int64_t) * indices.size();
    auto indices_tensor = std::make_shared<tensor::Tensor>(kNumberTypeInt64, indices_shp, indices.data(), shp_buf_size);
    new_normalized_slice_index_node = NewValueNode(indices_tensor->ToAbstract()->BuildValue());
  } else {
    AnfNodePtr shape_node = NewCNode({NewValueNode(prim::kPrimShape), data_node}, res_graph_);
    auto normalize_slice_prim = std::make_shared<Primitive>(kPrimNormalizeSlice->name());
    normalize_slice_prim->SetAttrs({{ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))},
                                    {ops::kTupleIndexTypes, MakeValue(tuple_index_types)}});

    auto normalize_slice_index_vnode = NewValueNode(normalize_slice_prim);
    AnfNodePtrList normalize_slice_input{normalize_slice_index_vnode};
    auto normalize_slice_info = NormalizeSlice({start_abs, stop_abs, step_abs}, shape_node, slice_index_node);
    normalize_slice_input.insert(normalize_slice_input.end(), normalize_slice_info.begin(), normalize_slice_info.end());
    normalize_slice_input.emplace_back(NewValueNode(SizeToLong(0)));
    auto normalize_slice_index_cnode = res_graph_->NewCNode(normalize_slice_input);
    auto prim = std::make_shared<Primitive>(kPrimNormalizeTupleIndex->name());
    prim->SetAttrs({{ops::kOriginIndexType, MakeValue(ops::kSliceIndex)},
                    {ops::kTupleIndexTypes, MakeValue(tuple_index_types)},
                    {ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))}});
    auto normalize_index_node = NewValueNode(prim);
    new_normalized_slice_index_node =
      res_graph_->NewCNode({normalize_index_node, data_node, normalize_slice_index_cnode});
  }
  return new_normalized_slice_index_node;
}

AnfNodePtr TensorIndex::NoneIndexToTensor(const AnfNodePtr &data_node, const std::vector<int64_t> &tuple_index_types,
                                          const AnfNodePtr &none_index_node, const size_t dim_index) {
  auto prim = std::make_shared<Primitive>(kPrimNormalizeTupleIndex->name());
  prim->SetAttrs({{ops::kOriginIndexType, MakeValue(ops::kNoneIndex)},
                  {ops::kTupleIndexTypes, MakeValue(tuple_index_types)},
                  {ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))}});
  auto normalize_index_node = NewValueNode(prim);
  auto new_normalized_slice_node = res_graph_->NewCNode({normalize_index_node, data_node, none_index_node});
  return new_normalized_slice_node;
}

AnfNodePtr TensorIndex::EllipsisIndexToTensor(const AnfNodePtr &data_node,
                                              const std::vector<int64_t> &tuple_index_types,
                                              const AnfNodePtr &none_index_node, const size_t dim_index) {
  auto prim = std::make_shared<Primitive>(kPrimNormalizeTupleIndex->name());
  prim->SetAttrs({{ops::kOriginIndexType, MakeValue(ops::kEllipsisIndex)},
                  {ops::kTupleIndexTypes, MakeValue(tuple_index_types)},
                  {ops::kTupleIndexAxis, MakeValue(SizeToLong(dim_index))}});
  auto normalize_index_node = NewValueNode(prim);
  auto new_normalized_slice_node = res_graph_->NewCNode({normalize_index_node, data_node, none_index_node});
  return new_normalized_slice_node;
}

std::vector<AnfNodePtr> TensorIndex::NormalizeTupleIndex(
  const AnfNodePtr &data_node, const AnfNodePtr &index_node, const std::vector<int64_t> &tuple_index_types,
  const IndexHandleLevel index_handle_level, const bool has_ellipsis, const abstract::AbstractTuplePtr &tuple_abs_ptr,
  const std::vector<int64_t> &bool_tensor_range, int64_t expand_dims_mask) {
  std::vector<AnfNodePtr> normalized_tensors;
  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    auto new_index_node =
      res_graph_->NewCNode({NewValueNode(kPrimTupleGetItem), index_node, NewValueNode(SizeToLong(i))});
    AnfNodePtr index_item = NewValueNode(index_abs->BuildValue());
    const TypeId index_type_id = index_abs->BuildType()->type_id();
    AnfNodePtr shape_node = NewCNode({NewValueNode(prim::kPrimShape), data_node}, res_graph_);
    if (bool_tensor_range[i] == 1) {
      new_index_node = res_graph_->NewCNode({NewValueNode(kPrimNonZero), new_index_node});
      auto tensor_shape = index_abs->BuildShape()->cast<abstract::ShapePtr>()->shape();
      for (size_t j = 0; j < tensor_shape.size(); j++) {
        auto gather_index_tensor = std::make_shared<tensor::Tensor>(SizeToLong(j));
        auto gather_index_tensor_node = NewValueNode(gather_index_tensor->ToAbstract()->BuildValue());
        new_index_node = res_graph_->NewCNode(
          {NewValueNode(kPrimGather), new_index_node, gather_index_tensor_node, NewValueNode(SizeToLong(1))});
        new_index_node =
          res_graph_->NewCNode({NewValueNode(kPrimReshape), new_index_node, NewValueNode(std::vector<int64_t>{-1})});
        normalized_tensors.emplace_back(new_index_node);
      }
      continue;
    } else if (bool_tensor_range[i] == 0) {
      continue;
    }
    if (CheckTypeIsInstance<TypeId>(index_type_id,
                                    {kNumberTypeInt8, kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt64})) {
      auto new_index_item = IntIndexToTensor(data_node, tuple_index_types, index_abs, i, expand_dims_mask);
      normalized_tensors.emplace_back(new_index_item);
    } else if (CheckTypeIsInstance<TypeId>(index_type_id, {kObjectTypeList, kObjectTypeTuple})) {
      auto new_index_item = SequenceIndexToTensor(data_node, tuple_index_types, index_abs, i);
      normalized_tensors.emplace_back(new_index_item);
    } else if (index_type_id == kObjectTypeTensorType) {
      auto cast = prim::GetPythonOps("cast", "mindspore.ops.functional");
      ValueNodePtr cast_vnode = NewValueNode(cast);
      auto new_index_item = res_graph_->NewCNode({cast_vnode, new_index_node, NewValueNode(kInt64)});
      normalized_tensors.emplace_back(new_index_item);
    } else if (index_type_id == kObjectTypeSlice) {
      auto new_index_item = SliceIndexToTensor(data_node, shape_node, tuple_index_types, index_item,
                                               dyn_cast<abstract::AbstractSlice>(index_abs), i, index_handle_level);
      normalized_tensors.emplace_back(new_index_item);
    } else if (index_type_id == kMetaTypeNone) {
      auto new_index_item = NoneIndexToTensor(data_node, tuple_index_types, NewValueNode(static_cast<int64_t>(0)), i);
      normalized_tensors.emplace_back(new_index_item);
    } else if (index_type_id == kNumberTypeBool) {
      if (IsAnyValue(index_abs) || GetValue<bool>(index_abs->BuildValue()) == false) {
        MS_EXCEPTION(IndexError) << "Bool element of tuple index must be 'True', but got 'False'.";
      }
      normalized_tensors.emplace_back(NewValueNode(std::make_shared<tensor::Tensor>(std::vector<int64_t>{0})));
    } else if (index_type_id == kMetaTypeEllipsis) {
      continue;
    }
  }
  // Normalize ellipse index in tuple by transfer_ellipse_slice because the nums of ellipse occupy dims unknown.
  if (has_ellipsis) {
    size_t index_size = IsDynamicRank(data_shape_) ? 8 : data_shape_.size();
    index_size = index_size - normalized_tensors.size();
    for (size_t i = 0; i < index_size; i++) {
      auto new_index_item =
        EllipsisIndexToTensor(data_node, tuple_index_types, NewValueNode(static_cast<int64_t>(0)), i);
      normalized_tensors.emplace_back(new_index_item);
    }
  }
  return normalized_tensors;
}
void TensorIndexGetitem::GetStrideInfoFromTuple(const AnfNodePtr &data_node, const AnfNodePtr &index_node,
                                                const std::vector<int64_t> &tuple_index_types,
                                                const IndexHandleLevel index_handle_level, const bool has_ellipsis,
                                                const abstract::AbstractTuplePtr &tuple_abs_ptr) {
  AnfNodePtrList begin_strides{NewValueNode(kPrimMakeTuple)};
  AnfNodePtrList end_strides{NewValueNode(kPrimMakeTuple)};
  AnfNodePtrList step_strides{NewValueNode(kPrimMakeTuple)};
  std::vector<int64_t> const_begin_strides;
  std::vector<int64_t> const_end_strides;
  std::vector<int64_t> const_step_strides;
  auto one_tensor = std::make_shared<tensor::Tensor>(std::vector<int64_t>({1}));
  auto one_tensor_node = NewValueNode(one_tensor->ToAbstract()->BuildValue());
  int64_t shrink_axis = 0;
  size_t index_count = 0;
  bool has_int = false;
  size_t ellipsis_count = 0;
  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    auto new_index_node =
      res_graph_->NewCNode({NewValueNode(kPrimTupleGetItem), index_node, NewValueNode(SizeToLong(i))});
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    const TypeId index_type_id = index_abs->BuildType()->type_id();
    if (index_type_id == kMetaTypeNone) {
      if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
        const_begin_strides.emplace_back(0);
        const_end_strides.emplace_back(1);
        const_step_strides.emplace_back(1);
      } else {
        auto zero_tensor = std::make_shared<tensor::Tensor>(std::vector<int64_t>({0}));
        auto zero_tensor_node = NewValueNode(zero_tensor->ToAbstract()->BuildValue());
        begin_strides.emplace_back(zero_tensor_node);
        end_strides.emplace_back(one_tensor_node);
        step_strides.emplace_back(one_tensor_node);
      }
    } else if (index_type_id == kObjectTypeTensorType) {
      if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
        auto tensor_abs = index_abs->BuildValue()->cast<mindspore::tensor::TensorPtr>();
        if (tensor_abs->data_type() != kNumberTypeInt64) {
          MS_EXCEPTION(IndexError) << "Basic index in tuple must be int64";
        }
        const_begin_strides.emplace_back(*reinterpret_cast<int64_t *>(tensor_abs->data_c()));
        const_end_strides.emplace_back(const_begin_strides.back() + 1);
        const_step_strides.emplace_back(1);
      } else {
        auto expand_dim_prims = std::make_shared<Primitive>(kPrimExpandDims->name());
        auto expand_dim_nodes = NewValueNode(expand_dim_prims);
        new_index_node = res_graph_->NewCNode({expand_dim_nodes, new_index_node, NewValueNode(0)});
        auto cast = prim::GetPythonOps("cast", "mindspore.ops.functional");
        ValueNodePtr cast_vnode = NewValueNode(cast);
        new_index_node = res_graph_->NewCNode({cast_vnode, new_index_node, NewValueNode(kInt64)});
        begin_strides.emplace_back(new_index_node);
        end_strides.emplace_back(res_graph_->NewCNode({NewValueNode(kPrimAdd), new_index_node, one_tensor_node}));
        step_strides.emplace_back(one_tensor_node);
      }
    } else if (index_type_id == kNumberTypeInt64) {
      if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
        const_begin_strides.emplace_back(GetValue<int64_t>(index_abs->BuildValue()));
        const_end_strides.emplace_back(const_begin_strides.back() + 1);
        const_step_strides.emplace_back(1);
      } else {
        auto new_index_item = IntIndexToTensor(data_node, tuple_index_types, index_abs, i, 0);
        auto expand_dim_prims = std::make_shared<Primitive>(kPrimExpandDims->name());
        auto expand_dim_nodes = NewValueNode(expand_dim_prims);
        new_index_item = res_graph_->NewCNode({expand_dim_nodes, new_index_item, NewValueNode(0)});
        begin_strides.emplace_back(new_index_item);
        end_strides.emplace_back(res_graph_->NewCNode({NewValueNode(kPrimAdd), new_index_item, one_tensor_node}));
        step_strides.emplace_back(one_tensor_node);
      }
      shrink_axis += 1 << index_count;
      index_count += 1;
      has_int = true;
    } else if (index_type_id == kObjectTypeSlice) {
      bool is_empty_slice = false;
      AnfNodePtr dim_axis_node = NewValueNode(0);
      if (IsDynamic(data_shape_)) {
        auto normalize_dim_index_prim = std::make_shared<Primitive>(kPrimNormalizeDimIndex->name());
        normalize_dim_index_prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
        auto normalize_dim_index_node = NewValueNode(normalize_dim_index_prim);
        dim_axis_node = res_graph_->NewCNode(
          {normalize_dim_index_node, data_node, NewValueNode(SizeToLong(i)), NewValueNode(SizeToLong(0))});
      } else {
        dim_axis_node = NewValueNode(SizeToLong(NormalizeDimIndex(data_shape_.size(), i, tuple_index_types)));
      }
      AnfNodePtr normalized_slice_node =
        NormalizeSliceInfo(data_node, new_index_node, index_handle_level, dyn_cast<abstract::AbstractSlice>(index_abs),
                           &is_empty_slice, dim_axis_node);
      if (is_empty_slice) {
        MS_EXCEPTION(IndexError) << "The slice in tuple index can't be empty.";
      }
      if (normalized_slice_node->isa<ValueNode>()) {
        auto slice_info = GetValue<std::vector<int64_t>>(GetValueNode(normalized_slice_node));
        const_begin_strides.emplace_back(slice_info[kIndex0]);
        const_end_strides.emplace_back(slice_info[kIndex1]);
        const_step_strides.emplace_back(slice_info[kIndex2]);
      } else {
        auto begin_stride = res_graph_->NewCNode(
          {NewValueNode(prim::kPrimTupleGetItem), normalized_slice_node, NewValueNode(SizeToLong(kIndex0))});
        begin_strides.emplace_back(begin_stride);

        auto end_stride = res_graph_->NewCNode(
          {NewValueNode(prim::kPrimTupleGetItem), normalized_slice_node, NewValueNode(SizeToLong(kIndex1))});
        end_strides.emplace_back(end_stride);

        auto step_stride = res_graph_->NewCNode(
          {NewValueNode(prim::kPrimTupleGetItem), normalized_slice_node, NewValueNode(SizeToLong(kIndex2))});
        step_strides.emplace_back(step_stride);
      }
      index_count += 1;
    } else if (index_type_id == kMetaTypeEllipsis) {
      if (ellipsis_count >= 1) {
        MS_EXCEPTION(ValueError) << "An index can have only one ellipsis (...)";
      }
      ellipsis_count += 1;
      if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
        size_t ellipse_position = 0;
        size_t not_ellipse_occupy_dims = 0;
        for (size_t j = 0; j < 8; j++) {
          if (tuple_index_types[j] == kMetaTypeEllipsis) {
            ellipse_position = j;
          } else if (tuple_index_types[j] != kTypeUnknown) {
            not_ellipse_occupy_dims += 1;
          }
        }
        size_t ellipsis_range_size = data_shape_.size() - not_ellipse_occupy_dims;
        for (size_t j = 0; j < ellipsis_range_size; j++) {
          const_begin_strides.emplace_back(0);
          if (ellipse_position + j >= data_shape_.size()) {
            MS_EXCEPTION(IndexError) << "Index size out of data dims.";
          }
          const_end_strides.emplace_back(data_shape_[ellipse_position + j]);
          const_step_strides.emplace_back(1);
        }
        index_count += ellipsis_range_size;
      } else {
        auto prim = std::make_shared<Primitive>(kPrimEllipsisIndexToSlice->name());
        prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
        auto ellipse_index_to_slice_node = NewValueNode(prim);
        AnfNodePtr normalized_ellipsis_node = res_graph_->NewCNode({ellipse_index_to_slice_node, data_node});
        auto begin_stride = res_graph_->NewCNode(
          {NewValueNode(prim::kPrimTupleGetItem), normalized_ellipsis_node, NewValueNode(SizeToLong(kIndex0))});
        begin_strides.emplace_back(begin_stride);
        auto end_stride = res_graph_->NewCNode(
          {NewValueNode(prim::kPrimTupleGetItem), normalized_ellipsis_node, NewValueNode(SizeToLong(kIndex1))});
        end_strides.emplace_back(end_stride);
        auto step_stride = res_graph_->NewCNode(
          {NewValueNode(prim::kPrimTupleGetItem), normalized_ellipsis_node, NewValueNode(SizeToLong(kIndex2))});
        step_strides.emplace_back(step_stride);
      }
    }
  }

  AnfNodePtr begin_stride = res_graph_->NewCNode(begin_strides);
  AnfNodePtr end_stride = res_graph_->NewCNode(end_strides);
  AnfNodePtr step_stride = res_graph_->NewCNode(step_strides);

  auto concat_prim = std::make_shared<Primitive>(kPrimConcat->name());
  concat_prim->set_attr(ops::kAxis, MakeValue(static_cast<int64_t>(0)));
  begin_stride = res_graph_->NewCNode({NewValueNode(concat_prim), begin_stride});
  end_stride = res_graph_->NewCNode({NewValueNode(concat_prim), end_stride});
  step_stride = res_graph_->NewCNode({NewValueNode(concat_prim), step_stride});

  if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
    begin_stride = NewValueNode(VectorToTuple(const_begin_strides)->BuildValue());
    end_stride = NewValueNode(VectorToTuple(const_end_strides)->BuildValue());
    step_stride = NewValueNode(VectorToTuple(const_step_strides)->BuildValue());
  }
  if (IsDynamicRank(data_shape_) && has_int && has_ellipsis) {
    shrink_axis = kZeroAnfValue;
  }

  auto prim = std::make_shared<Primitive>(kPrimStridedSlice->name());
  const std::vector<std::string> &input_names = {"x", "begin", "end", "strides"};
  const std::vector<std::string> &output_names = {"output"};
  prim->SetAttrs({{ops::kBeginMask, MakeValue(kZeroAnfValue)},
                  {ops::kEndMask, MakeValue(kZeroAnfValue)},
                  {ops::kEllipsisMask, MakeValue(kZeroAnfValue)},
                  {ops::kNewAxisMask, MakeValue(kZeroAnfValue)},
                  {ops::kShrinkAxisMask, MakeValue(shrink_axis)},
                  {kAttrInputNames, MakeValue(input_names)},
                  {kAttrOutputNames, MakeValue(output_names)}});
  ValueNodePtr strided_slice_vnode = NewValueNode(prim);
  auto slice_node = res_graph_->NewCNode({strided_slice_vnode, data_node, begin_stride, end_stride, step_stride});

  if (IsDynamicRank(data_shape_) && has_int && has_ellipsis) {
    auto get_shape_prim = std::make_shared<Primitive>(kPrimGetSqueezeSliceShape->name());
    get_shape_prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
    auto get_shape_node = NewValueNode(get_shape_prim);
    auto slice_shape_node = res_graph_->NewCNode({get_shape_node, slice_node});
    slice_node = res_graph_->NewCNode({NewValueNode(kPrimReshape), slice_node, slice_shape_node});
  }
  res_graph_->set_output(slice_node);
}

void TensorIndexGetitem::GetItemByTuple(const AnfNodePtr &input_data_node, const AnfNodePtr &index_node,
                                        const AbstractBasePtr &data, const abstract::AbstractTuplePtr &tuple_abs_ptr) {
  auto data_node = input_data_node;
  if (tuple_abs_ptr->empty()) {
    res_graph_->set_output(data_node);
  }
  IndexHandleLevel index_handle_level = PreHandleIndex(data, tuple_abs_ptr);

  // Get type of each index in tuple.
  bool has_ellipsis = false;
  size_t ellipsis_position = 0;
  size_t not_ellipsis_position_cnt = 0;
  size_t expand_dims_cnt = 0;
  std::vector<int64_t> bool_tensor_range;
  int64_t expand_dims_mask;
  auto tuple_index_types =
    GetTupleIndexType(tuple_abs_ptr, &has_ellipsis, &ellipsis_position, &not_ellipsis_position_cnt, &expand_dims_cnt,
                      &bool_tensor_range, &expand_dims_mask);
  if (!IsDynamicRank(data_shape_)) {
    if (not_ellipsis_position_cnt - expand_dims_cnt > data_shape_.size()) {
      MS_EXCEPTION(IndexError) << "Tuple index " << tuple_abs_ptr->ToString() << " out rang of tensor shape"
                               << data_shape_;
    }
  }

  // Expand dims if there are bool/None index
  size_t data_dim = data_shape_.size() + expand_dims_cnt;
  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    AnfNodePtr index_item;
    index_item = NewValueNode(index_abs->BuildValue());
    const TypeId index_type_id = index_abs->BuildType()->type_id();
    if (index_type_id == kMetaTypeNone || index_type_id == kNumberTypeBool) {
      if (!IsDynamicRank(data_shape_)) {
        size_t normalize_dim_index = NormalizeDimIndex(data_dim, i, tuple_index_types);
        data_shape_.insert(data_shape_.begin() + normalize_dim_index, 1);
      }
      auto normalize_dim_index_prim = std::make_shared<Primitive>(kPrimNormalizeDimIndex->name());
      normalize_dim_index_prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
      auto normalize_dim_index_node = NewValueNode(normalize_dim_index_prim);
      auto normalize_axis_cnode = res_graph_->NewCNode(
        {normalize_dim_index_node, data_node, NewValueNode(SizeToLong(i)), NewValueNode(SizeToLong(expand_dims_cnt))});
      expand_dims_cnt -= 1;
      ValueNodePtr expand_dim_vnode = NewValueNode(kPrimExpandDims);
      data_node = res_graph_->NewCNode({expand_dim_vnode, data_node, normalize_axis_cnode});
    }
  }

  const auto &indices_abs = tuple_abs_ptr->elements();
  if (std::all_of(indices_abs.begin(), indices_abs.end(), [](AbstractBasePtr index_abs) {
        if (index_abs->BuildType()->type_id() == kObjectTypeTensorType) {
          auto index_shape = index_abs->BuildShape()->cast<abstract::ShapePtr>()->shape();
          return index_shape.empty();
        }
        return CheckTypeIsInstance<TypeId>(index_abs->BuildType()->type_id(),
                                           {kNumberTypeInt64, kObjectTypeSlice, kMetaTypeEllipsis, kMetaTypeNone});
      })) {
    GetStrideInfoFromTuple(data_node, index_node, tuple_index_types, index_handle_level, has_ellipsis, tuple_abs_ptr);
    return;
  }

  // Get ellipse_occupy_dims_cnt
  MS_LOG(DEBUG) << "Tuple index types in TensorIndexing is: " << tuple_index_types;
  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    if (CheckTypeIsInstance<TypeId>(
          index_abs->BuildType()->type_id(),
          {kNumberTypeInt, kNumberTypeInt8, kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt64, kObjectTypeList,
           kObjectTypeTuple, kObjectTypeTensorType, kNumberTypeBool})) {
      break;
    }
  }
  auto normalized_tensors = NormalizeTupleIndex(data_node, index_node, tuple_index_types, index_handle_level,
                                                has_ellipsis, tuple_abs_ptr, bool_tensor_range, expand_dims_mask);
  auto get_tuple_index_info_prim = std::make_shared<Primitive>(kPrimGetTupleIndexInfo->name());
  get_tuple_index_info_prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
  auto get_tuple_index_info_node = NewValueNode(get_tuple_index_info_prim);
  AnfNodePtrList get_tuple_index_info_inputs{get_tuple_index_info_node, data_node};
  get_tuple_index_info_inputs.insert(get_tuple_index_info_inputs.end(), normalized_tensors.begin(),
                                     normalized_tensors.end());
  for (size_t i = normalized_tensors.size(); i < 8; i++) {
    get_tuple_index_info_inputs.emplace_back(NewValueNode(std::vector<int64_t>{1}));
  }
  auto tuple_index_info_node = NewCNode(get_tuple_index_info_inputs, res_graph_);

  auto broad_cast_shape_node = res_graph_->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), tuple_index_info_node, NewValueNode(SizeToLong(kIndex0))});

  auto new_index_shape_node = res_graph_->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), tuple_index_info_node, NewValueNode(SizeToLong(kIndex1))});

  auto final_shape_node = res_graph_->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), tuple_index_info_node, NewValueNode(SizeToLong(kIndex2))});

  auto tensor_index_transfer =
    prim::GetPythonOps("_tuple_index_transfer", "mindspore.ops.composite.multitype_ops._compile_utils");
  auto broadcast_to = prim::GetPythonOps("broadcast_to", "mindspore.ops.function.array_func");
  ValueNodePtr tensor_index_transfer_node = NewValueNode(tensor_index_transfer);
  ValueNodePtr broadcast_to_node = NewValueNode(broadcast_to);
  size_t slice_index_count = 0;
  std::vector<AnfNodePtr> new_normalized_tensors{};
  auto new_tuple_index_types = tuple_index_types;
  for (size_t i = 0; i < tuple_index_types.size(); i++) {
    if (new_tuple_index_types[i] == kMetaTypeEllipsis) {
      new_tuple_index_types.erase(new_tuple_index_types.begin() + i);
      new_tuple_index_types.emplace_back(kMetaTypeEllipsis);
      break;
    }
  }
  for (size_t i = 0; i < normalized_tensors.size(); i++) {
    AnfNodePtr new_tensor_index = normalized_tensors[i];
    if (new_tuple_index_types[i] == kObjectTypeTensorType) {
      new_tensor_index = NewCNode(
        {tensor_index_transfer_node, broad_cast_shape_node, final_shape_node, new_index_shape_node, new_tensor_index},
        res_graph_);
    } else {
      auto new_slice_shape_node = res_graph_->NewCNode({NewValueNode(prim::kPrimTupleGetItem), tuple_index_info_node,
                                                        NewValueNode(SizeToLong(kIndex3 + slice_index_count))});
      new_tensor_index = NewCNode({NewValueNode(kPrimReshape), new_tensor_index, new_slice_shape_node}, res_graph_);
      new_tensor_index = NewCNode({broadcast_to_node, new_tensor_index, final_shape_node}, res_graph_);
      slice_index_count += 1;
    }
    if (!IsDynamicRank(data_shape_) || !has_ellipsis) {
      ValueNodePtr expand_dim_vnode = NewValueNode(kPrimExpandDims);
      new_tensor_index =
        res_graph_->NewCNode({expand_dim_vnode, new_tensor_index, NewValueNode(static_cast<int64_t>(-1))});
    }
    new_normalized_tensors.emplace_back(new_tensor_index);
  }

  if (IsDynamicRank(data_shape_) && has_ellipsis) {
    auto prim = std::make_shared<Primitive>(kPrimRemakeTupleIndex->name());
    prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
    std::vector<AnfNodePtr> remake_tuple_inputs = {NewValueNode(prim)};
    remake_tuple_inputs.emplace_back(data_node);
    remake_tuple_inputs.insert(remake_tuple_inputs.end(), new_normalized_tensors.begin(), new_normalized_tensors.end());
    AnfNodePtr indices_node = NewCNode(remake_tuple_inputs, res_graph_);
    auto gather_nd_node = NewCNode({NewValueNode(kPrimGatherNd), data_node, indices_node}, res_graph_);
    res_graph_->set_output(gather_nd_node);
  } else {
    std::vector<AnfNodePtr> remake_tuple_inputs(new_normalized_tensors.begin(),
                                                new_normalized_tensors.begin() + SizeToLong(not_ellipsis_position_cnt));
    remake_tuple_inputs.insert(remake_tuple_inputs.begin() + SizeToLong(ellipsis_position),
                               new_normalized_tensors.begin() + SizeToLong(not_ellipsis_position_cnt),
                               new_normalized_tensors.end());

    remake_tuple_inputs.insert(remake_tuple_inputs.begin(), NewValueNode(prim::kPrimMakeTuple));
    auto remake_tuple = NewCNode(remake_tuple_inputs, res_graph_);

    auto concat_prim = std::make_shared<Primitive>(kPrimConcat->name());
    concat_prim->set_attr(ops::kAxis, MakeValue(static_cast<int64_t>(-1)));
    AnfNodePtr indices_node = res_graph_->NewCNode({NewValueNode(concat_prim), remake_tuple});
    auto gather_nd_node = NewCNode({NewValueNode(kPrimGatherNd), data_node, indices_node}, res_graph_);
    res_graph_->set_output(gather_nd_node);
  }
}

void TensorIndexSetitem::SetItemBySlice(const AnfNodePtr &data_node, const AnfNodePtr &index_node,
                                        const AnfNodePtr &value_node, const AbstractBasePtr &data,
                                        const abstract::AbstractSlicePtr &abs_slice_ptr, const AbstractBasePtr &value) {
  IndexHandleLevel index_handle_level = PreHandleIndex(data, abs_slice_ptr);
  AnfNodePtr value_shape_node;
  AnfNodePtrList output_nodes{NewValueNode(kPrimMakeTuple)};
  if (index_handle_level == IndexHandleLevel::kHandleByConstFold) {
    bool is_empty_slice = false;
    AnfNodePtr normalized_slice_node = NormalizeSliceInfo(data_node, index_node, index_handle_level, abs_slice_ptr,
                                                          &is_empty_slice, NewValueNode(static_cast<int64_t>(0)));
    if (is_empty_slice) {
      auto stub_empty_output = NewValueNode(SizeToLong(0));
      output_nodes = {NewValueNode(kPrimMakeTuple),
                      stub_empty_output,
                      stub_empty_output,
                      stub_empty_output,
                      stub_empty_output,
                      stub_empty_output,
                      stub_empty_output};
      return res_graph_->set_output(res_graph_->NewCNode(output_nodes));
    }
    auto slice_info = GetValue<std::vector<int64_t>>(GetValueNode(normalized_slice_node));
    int64_t start = slice_info[kIndex0];
    int64_t stop = slice_info[kIndex1];
    int64_t step = slice_info[kIndex2];
    std::vector<int64_t> indices;
    for (int64_t i = start; i < stop; i += step) {
      indices.emplace_back(i);
    }
    ShapeVector indices_shp({static_cast<int64_t>(indices.size()), 1});
    auto shp_buf_size = sizeof(int64_t) * indices.size();
    auto indices_tensor = std::make_shared<tensor::Tensor>(kNumberTypeInt64, indices_shp, indices.data(), shp_buf_size);
    output_nodes.emplace_back(NewValueNode(indices_tensor->ToAbstract()->BuildValue()));
    auto value_shape = data_shape_;
    value_shape[0] = SizeToLong(indices.size());
    value_shape_node = NewValueNode(std::vector<int64_t>(value_shape));
    output_nodes.emplace_back(value_shape_node);
    output_nodes.emplace_back(NewValueNode(start));
    output_nodes.emplace_back(NewValueNode(stop));
    output_nodes.emplace_back(NewValueNode(step));
  } else {
    auto start_abs = abs_slice_ptr->start();
    auto stop_abs = abs_slice_ptr->stop();
    auto step_abs = abs_slice_ptr->step();
    AnfNodePtr shape_node = NewCNode({NewValueNode(prim::kPrimShape), data_node}, res_graph_);
    AnfNodePtrList slice_to_indices{NewValueNode(prim::kPrimSliceToIndices)};
    auto stride_slice_input = NormalizeSlice({start_abs, stop_abs, step_abs}, shape_node, index_node);
    const size_t slice_to_indices_output_size = 5;
    slice_to_indices.insert(slice_to_indices.end(), stride_slice_input.begin(), stride_slice_input.end());
    auto slice_to_indices_node = res_graph_->NewCNode(slice_to_indices);
    for (size_t i = 0; i < slice_to_indices_output_size; i++) {
      output_nodes.emplace_back(
        res_graph_->NewCNode({NewValueNode(kPrimTupleGetItem), slice_to_indices_node, NewValueNode(SizeToLong(i))}));
    }
  }
  auto new_value_node = value_node;
  auto type_id = dyn_cast<abstract::AbstractTensor>(data)->element()->BuildType();
  if (value->isa<abstract::AbstractTensor>()) {
    auto cast = prim::GetPythonOps("cast", "mindspore.ops.functional");
    ValueNodePtr cast_vnode = NewValueNode(cast);
    new_value_node = res_graph_->NewCNode({cast_vnode, value_node, NewValueNode(type_id)});
  } else if (value->isa<abstract::AbstractScalar>()) {
    new_value_node = res_graph_->NewCNode(
      {NewValueNode(prim::kPrimFill), NewValueNode(type_id), NewValueNode(ShapeVector()), value_node});
  } else if (value->isa<abstract::AbstractSequence>()) {
    auto sequence_to_tensor =
      prim::GetPythonOps("sequence_to_tensor", "mindspore.ops.composite.multitype_ops._compile_utils");
    ValueNodePtr sequence_to_tensor_node = NewValueNode(sequence_to_tensor);
    new_value_node = res_graph_->NewCNode({sequence_to_tensor_node, value_node, NewValueNode(type_id)});
  }
  output_nodes.emplace_back(new_value_node);
  res_graph_->set_output(res_graph_->NewCNode(output_nodes));
}

FuncGraphPtr TensorIndexSetitem::GenerateFuncGraph(const AbstractBasePtrList &args_abs_list) {
  size_t arg_length = args_abs_list.size();
  const size_t min_args_size = 3;
  if (arg_length != min_args_size) {
    MS_LOG(EXCEPTION) << "The TensorIndexSetitem operator requires arguments, but got " << arg_length << ".";
  }
  res_graph_ = std::make_shared<FuncGraph>();
  res_graph_->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  res_graph_->debug_info()->set_name("TensorIndexSetitem");
  AnfNodePtr data_node = res_graph_->add_parameter();
  AnfNodePtr index_node = res_graph_->add_parameter();
  AnfNodePtr value_node = res_graph_->add_parameter();

  if (args_abs_list[1]->isa<abstract::AbstractSlice>()) {
    (void)SetItemBySlice(data_node, index_node, value_node, args_abs_list[0],
                         dyn_cast<abstract::AbstractSlice>(args_abs_list[kIndex1]), args_abs_list[kIndex2]);
  }

  return res_graph_;
}

void HandleZeroTupleIndex::GetItemByTuple(const AnfNodePtr &input_data_node, const AnfNodePtr &index_node,
                                          const AbstractBasePtr &data,
                                          const abstract::AbstractTuplePtr &tuple_abs_ptr) {
  auto data_node = input_data_node;
  if (tuple_abs_ptr->empty()) {
    res_graph_->set_output(data_node);
  }
  IndexHandleLevel index_handle_level = PreHandleIndex(data, tuple_abs_ptr);

  // Get type of each index in tuple.
  bool has_ellipsis = false;
  size_t ellipsis_position = 0;
  size_t not_ellipsis_position_cnt = 0;
  size_t expand_dims_cnt = 0;
  std::vector<int64_t> bool_tensor_range;
  int64_t expand_dims_mask;
  auto tuple_index_types =
    GetTupleIndexType(tuple_abs_ptr, &has_ellipsis, &ellipsis_position, &not_ellipsis_position_cnt, &expand_dims_cnt,
                      &bool_tensor_range, &expand_dims_mask);
  if (std::all_of(bool_tensor_range.begin(), bool_tensor_range.end(), [](int x) { return x == -1; })) {
    auto stub_tensor = std::make_shared<tensor::Tensor>(1);
    auto stub_tensor_node = NewValueNode(stub_tensor->ToAbstract()->BuildValue());
    res_graph_->set_output(stub_tensor_node);
    return;
  }

  // Expand dims if there are bool/None index
  size_t data_dim = data_shape_.size() + expand_dims_cnt;
  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    AnfNodePtr index_item;
    index_item = NewValueNode(index_abs->BuildValue());
    const TypeId index_type_id = index_abs->BuildType()->type_id();
    if (index_type_id == kMetaTypeNone || index_type_id == kNumberTypeBool) {
      if (!IsDynamicRank(data_shape_)) {
        size_t normalize_dim_index = NormalizeDimIndex(data_dim, i, tuple_index_types);
        data_shape_.insert(data_shape_.begin() + normalize_dim_index, 1);
      }
      auto normalize_dim_index_prim = std::make_shared<Primitive>(kPrimNormalizeDimIndex->name());
      normalize_dim_index_prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
      auto normalize_dim_index_node = NewValueNode(normalize_dim_index_prim);

      auto normalize_axis_cnode = res_graph_->NewCNode(
        {normalize_dim_index_node, data_node, NewValueNode(SizeToLong(i)), NewValueNode(SizeToLong(expand_dims_cnt))});
      expand_dims_cnt -= 1;
      ValueNodePtr expand_dim_vnode = NewValueNode(kPrimExpandDims);
      data_node = res_graph_->NewCNode({expand_dim_vnode, data_node, normalize_axis_cnode});
    }
  }

  // Get ellipse_occupy_dims_cnt
  MS_LOG(WARNING) << "Tuple index types in TensorIndexing is: " << tuple_index_types;
  for (size_t i = 0; i < tuple_abs_ptr->size(); i++) {
    const auto &index_abs = tuple_abs_ptr->elements()[i];
    if (CheckTypeIsInstance<TypeId>(
          index_abs->BuildType()->type_id(),
          {kNumberTypeInt, kNumberTypeInt8, kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt64, kObjectTypeList,
           kObjectTypeTuple, kObjectTypeTensorType, kNumberTypeBool})) {
      break;
    }
  }

  auto normalized_tensors = NormalizeTupleIndex(data_node, index_node, tuple_index_types, index_handle_level,
                                                has_ellipsis, tuple_abs_ptr, bool_tensor_range, expand_dims_mask);
  auto get_tuple_index_info_prim = std::make_shared<Primitive>(kPrimGetTupleIndexInfo->name());
  get_tuple_index_info_prim->set_attr(ops::kTupleIndexTypes, MakeValue(tuple_index_types));
  auto get_tuple_index_info_node = NewValueNode(get_tuple_index_info_prim);
  AnfNodePtrList get_tuple_index_info_inputs{get_tuple_index_info_node, data_node};
  get_tuple_index_info_inputs.insert(get_tuple_index_info_inputs.end(), normalized_tensors.begin(),
                                     normalized_tensors.end());
  for (size_t i = normalized_tensors.size(); i < 8; i++) {
    get_tuple_index_info_inputs.emplace_back(NewValueNode(std::vector<int64_t>{1}));
  }
  auto tuple_index_info_node = NewCNode(get_tuple_index_info_inputs, res_graph_);
  auto final_shape_node = res_graph_->NewCNode(
    {NewValueNode(prim::kPrimTupleGetItem), tuple_index_info_node, NewValueNode(SizeToLong(kIndex2))});
  res_graph_->set_output(final_shape_node);
}

FuncGraphPtr HandleZeroTupleIndex::GenerateFuncGraph(const AbstractBasePtrList &args_abs_list) {
  size_t arg_length = args_abs_list.size();
  const size_t min_args_size = 2;
  if (arg_length != min_args_size) {
    MS_LOG(EXCEPTION) << "The HandleZeroTupleIndex operator requires arguments, but got " << arg_length << ".";
  }
  res_graph_ = std::make_shared<FuncGraph>();
  res_graph_->set_flag(FUNC_GRAPH_FLAG_CORE, true);
  res_graph_->debug_info()->set_name("HandleZeroTupleIndex");
  AnfNodePtr data_node = res_graph_->add_parameter();
  AnfNodePtr index_node = res_graph_->add_parameter();

  if (args_abs_list[1]->isa<abstract::AbstractTuple>()) {
    (void)GetItemByTuple(data_node, index_node, args_abs_list[0], dyn_cast<abstract::AbstractTuple>(args_abs_list[1]));
  }
  return res_graph_;
}
}  // namespace prim
}  // namespace mindspore
