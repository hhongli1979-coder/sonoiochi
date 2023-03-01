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

#include "pybind_api/ir/tensor_index_py.h"

#include <pybind11/stl.h>

#include <memory>
#include <string>
#include <algorithm>
#include <utility>
#include <vector>
#include <functional>
#include "pybind11/pytypes.h"
#include "pipeline/jit/parse/parse_base.h"
#include "utils/hash_set.h"
#include "utils/log_adapter.h"

namespace mindspore {
using tensor::TensorPy;
namespace tensor {
using tensor::TensorIndex;

constexpr int64_t set_item_by_one_tensor = 0;
constexpr int64_t set_item_by_tuple_tensor = 1;
constexpr int64_t set_item_by_non_tensor = 2;
enum ValueTransferType : int64_t {
  TensorScatterUpdate,
  NumberToTensor,
  SequenceToTensor,
  ExpandDims,
  BroadCast,
  Cast,
  Reshape,
  ReshapeToSourceShape,
  Select,
  ByPass,
  ReSetItemByIndex,
  Fill,
  UpdateByCastValue,
  UpdateByValue,
  Gather,
  StrideSlice,
  StrideSliceWithMask,
  GatherND,
  CopySlice,
  SetItemByBool,
  EmptyTensor,
  SetItemByEllipsis
};

py::handle TensorIndex::py_input_object_ = py::none();
bool TensorIndex::is_ascend_ = false;
TensorIndex TensorIndex::SliceToArray(const TensorIndex &tensor_index, const ShapeVector &shape) {
  MS_EXCEPTION_IF_CHECK_FAIL(shape.size() > 0, "DataShape of Tensor can not be empty when sed item");
  Slice slice_info = Slice::NormalizeByDimSize(tensor_index.GetSlice(), shape[0]);
  int64_t start = slice_info.start();
  int64_t stop = slice_info.stop();
  int64_t step = slice_info.step();
  if ((start - stop) * step >= 0) {
    return TensorIndex(py::bool_(false));
  }
  int64_t n_dim = SizeToLong(shape.size());
  py::module np = py::module::import("numpy");
  py::tuple grids(n_dim);
  grids[0] = np.attr("arange")(py::int_(start), py::int_(stop), py::int_(step));
  for (int64_t i = 1; i < SizeToLong(shape.size()); i++) {
    grids[i] = np.attr("arange")(0, py::int_(shape[i]), 1, np.attr("int32"));
  }

  py::object mesh = np.attr("ix_")(*grids);
  py::tuple broadcast_mesh = np.attr("broadcast_arrays")(*mesh);
  return TensorIndex(np.attr("stack")(broadcast_mesh, -1));
}

TensorIndex TensorIndex::SliceToArray(const TensorPtr &index, const ShapeVector &final_shape, const int64_t &slice_cnt,
                                      const ShapeVector &broadcast_shape, const ShapeVector &slice_shape,
                                      const int64_t &fancy_position) {
  ShapeVector shape = ComputeSliceShape(slice_shape, broadcast_shape.size(), slice_cnt, fancy_position);

  py::module np = py::module::import("numpy");
  py::object array = TensorPy::AsNumpy(*index);
  array = np.attr("ndarray").attr("astype")(array, np.attr("int32"));
  array = np.attr("reshape")(array, py::cast(shape));

  int64_t len_gap = SizeToLong(final_shape.size()) - SizeToLong(shape.size());
  std::transform(final_shape.begin() + len_gap, final_shape.end(), shape.begin(), shape.begin(),
                 [](int64_t x, int64_t y) { return x / y; });
  return TensorIndex(np.attr("tile")(array, py::cast(shape)));
}

TensorIndex TensorIndex::BroadCastTensor(const ShapeVector &broadcast_shape, const ShapeVector &final_shape,
                                         const ShapeVector &new_shape, const TensorPtr &item) {
  py::object py_item = TensorPy::AsNumpy(*item);
  py::module np = py::module::import("numpy");
  py_item = np.attr("ndarray").attr("astype")(py_item, np.attr("int32"));
  py_item = BroadCastTo(broadcast_shape, py_item);
  return TensorIndex(BroadCastTo(final_shape, np.attr("reshape")(py_item, py::cast(new_shape))));
}

std::vector<TensorIndex> TensorIndex::TransformEllipsisToSlice(const ShapeVector &data_shape,
                                                               const std::vector<TensorIndex> &indices) {
  // Check if the tuple index len is longer than the data's dims and transform ellipsis in the indices
  // to several slice.
  int64_t py_index_size = SizeToLong(indices.size());
  int64_t ellipsis_occupy_dims = SizeToLong(data_shape.size());
  int64_t ellipsis_positions = INT_MIN;
  int64_t ellipsis_cnt = 0;
  for (int64_t i = 0; i < py_index_size; i++) {
    if (indices[i].IsSlice() || indices[i].IsInteger() || indices[i].IsTensor() || indices[i].is_sequence()) {
      ellipsis_occupy_dims -= 1;
    } else if (indices[i].IsEllipsis()) {
      if (ellipsis_cnt >= 1) {
        MS_LOG(EXCEPTION) << "An index can only have a single ellipsis('...')";
      }
      ellipsis_cnt += 1;
      ellipsis_positions = i;
    }
  }
  if (ellipsis_cnt == 0) {
    return indices;
  }
  if (ellipsis_occupy_dims < 0 && ellipsis_cnt >= 0) {
    MS_LOG(EXCEPTION) << "Tuple index " << TensorIndex::py_input_object_ << " out rang of tensor shape " << data_shape;
  }
  std::vector<TensorIndex> empty_slice(ellipsis_occupy_dims, TensorIndex(Slice()));
  std::vector<TensorIndex> new_indices(indices.begin(), indices.end());
  new_indices.insert(new_indices.erase(new_indices.begin() + ellipsis_positions), empty_slice.begin(),
                     empty_slice.end());
  return new_indices;
}

TensorIndex TensorIndex::FormatIndex(const TensorIndex &idx, const ShapeVector &data_shape, const int64_t &cur_dim) {
  MS_EXCEPTION_IF_CHECK_FAIL(cur_dim < SizeToLong(data_shape.size()), "Index out of data dims");
  int64_t dims_size = data_shape[cur_dim];
  if (idx.is_sequence()) {
    return TensorIndex::SequenceToTensor(idx, dims_size);
  } else if (idx.IsInteger()) {
    return TensorIndex(std::make_shared<Tensor>(idx.GetInteger() % dims_size));
  } else if (idx.IsTensor()) {
    TensorPtr tensor_idx = idx.GetTensor();
    MS_EXCEPTION_IF_NULL(tensor_idx);
    py::array new_idx = TensorPy::AsNumpy(*tensor_idx);
    if (tensor_idx->DataDim() == 0) {
      int64_t new_int_idx = new_idx.cast<int64_t>();
      new_int_idx = new_int_idx < 0 ? new_int_idx + dims_size : new_int_idx;
      return TensorIndex(std::make_shared<Tensor>(new_int_idx));
    }
    py::module np = py::module::import("numpy");
    new_idx = np.attr("select")(np.attr("less")(new_idx, 0), np.attr("add")(new_idx, py::int_(dims_size)), new_idx);
    return TensorIndex(new_idx);
  }
  return idx;
}

TensorIndex TensorIndex::IntToIndex(const int64_t &int_index, const ShapeVector &shape) {
  if (shape.empty()) {
    MS_LOG(EXCEPTION) << "data_shape of tensor is empty";
  }
  int64_t dim_size = shape[0];
  int32_t out_i = static_cast<int32_t>(((int_index + dim_size) % dim_size));
  if (shape.size() == 1) {
    return std::make_shared<Tensor>(kNumberTypeInt32, ShapeVector({1, 1}), &out_i, 4);
  }
  py::module np = py::module::import("numpy");
  ShapeVector index_shape(shape.begin() + 1, shape.end());
  int64_t grids_size = SizeToLong(shape.size()) - 1;
  py::tuple grids(grids_size);
  for (int64_t i = 1; i < SizeToLong(shape.size()); i++) {
    grids[i - 1] = np.attr("arange")(0, py::int_(shape[i]), 1, np.attr("int32"));
  }
  py::object mesh = np.attr("ix_")(*grids);
  py::tuple index(SizeToLong(shape.size()));
  index[0] = np.attr("full")(py::cast(index_shape), py::int_(out_i), np.attr("int32"));
  py::tuple broadcast_mesh = np.attr("broadcast_arrays")(*mesh);
  for (int64_t i = 1; i < SizeToLong(shape.size()); i++) {
    index[i] = broadcast_mesh[i - 1];
  }
  py::object output_index = np.attr("stack")(index, -1);
  return TensorIndex(TensorPy::MakeTensorOfNumpy(output_index));
}

std::tuple<std::vector<std::vector<int64_t>>, std::vector<int64_t>> TensorIndex::GetStrideInfoFromTuple(
  const ShapeVector &data_shape, const std::vector<TensorIndex> &tuple_index) {
  auto data_dim = SizeToLong(data_shape.size());
  auto tuple_index_len = SizeToLong(tuple_index.size());

  int64_t stride_slice_info_size = std::min(tuple_index_len, data_dim);
  std::vector<int64_t> begin_info(stride_slice_info_size);
  std::vector<int64_t> end_info(stride_slice_info_size);
  std::vector<int64_t> step_info(stride_slice_info_size);

  int64_t shrink_axis = 0, index_count = 0, ellipsis_count = 0;

  for (int64_t i = 0; i < stride_slice_info_size; i++) {
    TensorIndex index = tuple_index[i];

    int64_t dim_size = data_shape[i];
    if (index.IsSlice()) {
      Slice slice_info = Slice::NormalizeByDimSize(index.GetSlice(), dim_size);
      begin_info[i] = slice_info.start();
      end_info[i] = slice_info.stop();
      step_info[i] = slice_info.step();
      index_count += 1;
    } else if (index.IsInteger()) {
      begin_info[i] = index.GetInteger();
      end_info[i] = index.GetInteger() + 1;
      step_info[i] = 1;
      shrink_axis += pow(2, index_count);
      index_count += 1;
    } else if (index.IsEllipsis()) {
      ellipsis_count = ellipsis_count + 1;
      if (ellipsis_count > 1) {
        MS_EXCEPTION(ValueError) << "An Tensor index can have only one ellipsis (...) ";
      }
      auto ellipsis_range_size = data_dim - tuple_index_len + 1;
      for (auto j = 0; j < ellipsis_range_size; j++) {
        MS_EXCEPTION_IF_CHECK_FAIL(index_count + j < stride_slice_info_size && index_count + j < data_dim,
                                   "Index out of data dims");
        begin_info[index_count + j] = 0;
        end_info[index_count + j] = data_shape[index_count + j];
        step_info[index_count + j] = 1;
      }
      index_count += ellipsis_range_size;
    } else {
      MS_EXCEPTION(TypeError) << "Not supported index data type, got " << TensorIndex::py_input_object_ << "type is "
                              << TensorIndex::py_input_object_.get_type() << ".";
    }
  }

  int64_t begin_mask = 0, end_mask = 0;

  for (int64_t i = 0; i < tuple_index_len; i++) {
    if (tuple_index[i].IsSlice()) {
      Slice slice_info = tuple_index[i].GetSlice();
      if (slice_info.start_init_by_none()) {
        begin_mask += std::pow(2, i);
      }
      if (slice_info.stop_init_by_none()) {
        end_mask += std::pow(2, i);
      }
    }
  }
  for (int64_t i = tuple_index_len; i < data_dim; i++) {
    begin_mask += std::pow(2, i);
    end_mask += std::pow(2, i);
  }

  return std::make_tuple(std::vector<std::vector<int64_t>>({begin_info, end_info, step_info}),
                         std::vector<int64_t>({begin_mask, end_mask, shrink_axis}));
}

// ***********************************************utils*******************************************

template <typename T>
static inline py::tuple VectorToPyTuple(const std::vector<T> &item_shape) {
  int64_t tuple_size = SizeToLong(item_shape.size());
  py::tuple out(tuple_size);
  for (int64_t i = 0; i < tuple_size; i++) {
    out[i] = item_shape[i];
  }
  return out;
}

static inline ShapeVector BroadCastShape(const ShapeVector &x_shape, const ShapeVector &y_shape) {
  if (x_shape == y_shape) {
    return x_shape;
  }
  int64_t x_len = SizeToLong(x_shape.size());
  int64_t y_len = SizeToLong(y_shape.size());
  int64_t length = std::min(x_len, y_len);
  ShapeVector broadcast_shape_back;

  for (int64_t i = -length; i < 0; i++) {
    if (x_shape[i] == 1) {
      broadcast_shape_back.emplace_back(y_shape[i]);
    } else if (y_shape[i] == 1) {
      broadcast_shape_back.emplace_back(x_shape[i]);
    } else if (x_shape[i] == y_shape[i]) {
      broadcast_shape_back.emplace_back(x_shape[i]);
    } else {
      MS_LOG(EXCEPTION) << "For BroadCastShape, x.shape and y.shape need to broadcast. The value of x.shape["
                        << std::to_string(i) << "] or y.shape[" << std::to_string(i)
                        << "] must be 1 or -1 when they are not the same but got x.shape =" << x_shape
                        << "and y.shape = " << y_shape;
    }
  }
  ShapeVector broadcast_shape_front;
  if (length == x_len) {
    broadcast_shape_front.insert(broadcast_shape_front.end(), y_shape.begin(), y_shape.begin() + y_len - length);
  } else {
    broadcast_shape_front.insert(broadcast_shape_front.end(), x_shape.begin(), x_shape.begin() + x_len - length);
  }
  broadcast_shape_front.insert(broadcast_shape_front.end(), broadcast_shape_back.begin(), broadcast_shape_back.end());
  return broadcast_shape_front;
}

static inline ShapeVector BroadCastShape(const std::vector<ShapeVector> &tensor_indexes_shapes) {
  if (tensor_indexes_shapes.empty()) {
    return {};
  }
  return std::accumulate(tensor_indexes_shapes.begin(), tensor_indexes_shapes.end(), tensor_indexes_shapes[0],
                         [](const auto &output_shape, const auto &tensor_indexes_shape) {
                           return BroadCastShape(broadcast_shape, tensor_indexes_shape);
                         });
}

static inline void RemNotExpandedDims(int64_t *idx_advanced, const bool &expand_true, const int64_t &tensor_index_ndim,
                                      const int64_t &rem_ndim, std::vector<bool> *not_expanded_dim) {
  if (*idx_advanced != -1) {
    std::vector<bool> tensor_dims(tensor_index_ndim, true);
    if (expand_true) {
      tensor_dims = {False};
    }
    not_expanded_dim->insert(not_expanded_dim->begin() + *idx_advanced, tensor_dims.begin(), tensor_dims.end());
  }
  std::vector<bool> rem_ndim_vector(rem_ndim, true);
  not_expanded_dim->insert(not_expanded_dim->end(), rem_ndim_vector.begin(), rem_ndim_vector.end());
  int64_t count_leading_false = 0;
  while (count_leading_false < SizeToLong(not_expanded_dim->size()) && !((*not_expanded_dim)[count_leading_false])) {
    count_leading_false += 1;
  }
  *idx_advanced = std::max((int64_t)0, *idx_advanced - count_leading_false);
  return;
}

static inline ShapeVector FilterExpandedDims(const ShapeVector &shape, const std::vector<bool> &not_expanded_dim) {
  int64_t diff = SizeToLong(not_expanded_dim.size()) - SizeToLong(shape.size());
  if (diff < 0) {
    MS_LOG(EXCEPTION) << "filter expanded dims error " << diff;
  }
  std::vector<int64_t> res;
  int64_t index = std::min(shape.size(), not_expanded_dim.size() - diff);
  for (int64_t i = 0; i < index; i++) {
    if (not_expanded_dim[i + diff]) {
      res.emplace_back(shape[i]);
    }
  }
  return res;
}

static inline bool CheckTypeIsInstance(const TypeId &type, const std::vector<TypeId> &target_types) {
  return std::any_of(target_types.begin(), target_types.end(),
                     [&type](const auto &target_type) { return target_type == type; });
}

static inline ShapeVector GeneratePaddingShape(const ShapeVector &shape, const int64_t &length) {
  if (SizeToLong(shape.size()) > length) {
    MS_LOG(EXCEPTION) << "GeneratePaddingShape err";
  }
  ShapeVector pad_shape(length, 1);
  pad_shape.insert(pad_shape.begin(), shape.begin(), shape.end());
  return pad_shape;
}

static inline std::tuple<int64_t, py::object, ShapeVector> GetValueTransferType(const py::object &py_value,
                                                                                const int64_t &op_type,
                                                                                const Tensor &data,
                                                                                const ShapeVector &index_shape) {
  ValueTransferType value_transfer_type;
  py::object value_transfer_arg;
  ShapeVector value_shape = {};
  if (py::isinstance<tensor::Tensor>(py_value)) {
    value_transfer_type = ByPass;
    value_transfer_arg = py::none();
    TensorPtr value_ptr = py_value.cast<TensorPtr>();
    MS_EXCEPTION_IF_NULL(value_ptr);
    value_shape = value_ptr->shape();
  } else if (py::isinstance<py::int_>(py_value) || py::isinstance<py::float_>(py_value) ||
             py::isinstance<py::bool_>(py_value)) {
    value_transfer_type = NumberToTensor;
    value_transfer_arg = py::none();
  } else if (py::isinstance<py::list>(py_value) || py::isinstance<py::tuple>(py_value)) {
    value_transfer_type = SequenceToTensor;
    py::list py_value_list = py_value.cast<py::list>();
    if (!py_value_list.empty()) {
      value_shape.emplace_back(SizeToLong(py_value_list.size()));
      TensorPtr ele = py::isinstance<Tensor>(py_value_list[0]) ? py_value_list[0].cast<TensorPtr>()
                                                               : TensorPy::MakeTensor(py_value_list[0], data.Dtype());
      value_shape.insert(value_shape.end(), ele->shape().begin(), ele->shape().end());
    }
    ShapeVector data_shape = data.shape();
    if (op_type == set_item_by_one_tensor) {
      ShapeVector updates_shape(index_shape);
      updates_shape.insert(updates_shape.end(), data_shape.begin() + 1, data_shape.end());

    } else if (op_type == set_item_by_tuple_tensor) {
      ShapeVector updates_shape(index_shape);
      if (index_shape.back() < data.DataDim()) {
        updates_shape.insert(updates_shape.end(), data_shape.begin() + index_shape.back(), data_shape.end());
      }
    }
    value_transfer_arg = py::int_(op_type);
  } else {
    MS_LOG(EXCEPTION) << "SetTensorIndexByNumber error" << py_value;
  }
  return std::make_tuple((int64_t)value_transfer_type, value_transfer_arg, value_shape);
}

static inline void CheckSetItemIndex(const tensor::Tensor &data, const py::object &py_index,
                                     const py::object &py_value) {
  MS_EXCEPTION_IF_CHECK_FAIL(data.shape().size() > 0, "DataShape of Tensor can not be empty when sed item");
  bool invalid = !py::isinstance<py::int_>(py_value) && !py::isinstance<py::float_>(py_value) &&
                 !py::isinstance<py::bool_>(py_value) && !py::isinstance<py::list>(py_value) &&
                 !py::isinstance<py::tuple>(py_value) && !py::isinstance<Tensor>(py_value);
  if (invalid) {
    MS_LOG(EXCEPTION) << "only support numbers, Tensor, tuple, list as value, but got " << py_value << "with type"
                      << py_value.get_type();
  }

  invalid = !py::isinstance<Tensor>(py_index) && !py::isinstance<py::list>(py_index) &&
            !py::isinstance<py::tuple>(py_index) && !py::isinstance<py::bool_>(py_index) &&
            !py::isinstance<py::int_>(py_index) && !py::isinstance<py::slice>(py_index) &&
            !py::isinstance<py::none>(py_index) && !py::isinstance<py::ellipsis>(py_index);
  if (invalid) {
    MS_LOG(EXCEPTION)
      << "Only support integers, slices(`:`), ellipsis(`...`), None, bool, tensor with int, list and tuple, but got "
      << py_index << "with type" << py_index.get_type();
  }
  return;
}

// ***********************************************get get_item info*******************************************

// TensorGetitemByTuple
static inline std::tuple<ShapeVector, ShapeVector, ShapeVector, int64_t> GenerateIndexInfoFromTupleOfMixedTensors(
  const std::vector<int64_t> &tensor_positions, const std::vector<ShapeVector> &tensor_indexes_shapes,
  const ShapeVector &slice_shapes, const TensorIndex &py_fancy_position) {
  bool tensor_index_continue_tag = true;
  if (tensor_positions.empty()) {
    tensor_index_continue_tag = false;
  }
  for (int64_t i = 0; i < SizeToLong(tensor_positions.size()) - 1; i++) {
    if (tensor_positions[i + 1] != tensor_positions[i] + 1) {
      tensor_index_continue_tag = false;
      break;
    }
  }
  int64_t fancy_position = 0;
  if (py_fancy_position.IsNone()) {
    fancy_position = tensor_index_continue_tag ? tensor_positions[0] : 0;
  } else {
    fancy_position = py_fancy_position.GetInteger();
  }
  ShapeVector broadcast_shape = BroadCastShape(tensor_indexes_shapes);
  ShapeVector final_shape(slice_shapes.begin(), slice_shapes.begin() + fancy_position);
  final_shape.insert(final_shape.end(), broadcast_shape.begin(), broadcast_shape.end());
  final_shape.insert(final_shape.end(), slice_shapes.begin() + fancy_position, slice_shapes.end());
  ShapeVector index_tensor_new_shape(slice_shapes.size(), 1);
  index_tensor_new_shape.insert(index_tensor_new_shape.begin() + fancy_position, broadcast_shape.begin(),
                                broadcast_shape.end());
  return std::make_tuple(broadcast_shape, index_tensor_new_shape, final_shape, fancy_position);
}

static inline py::array TensorGetitemByTuple(const ShapeVector &data_shape, const std::vector<TensorIndex> &tuple_index,
                                             std::vector<int64_t> *data_transfer_type,
                                             std::vector<py::object> *data_transfer_args) {
  int64_t dims = SizeToLong(data_shape.size());
  std::vector<TensorPtr> tensor_indexes;

  std::vector<TensorPtr> tuple_index_new;
  std::vector<int64_t> slice_shapes;
  std::vector<int64_t> tensor_positions;
  std::vector<ShapeVector> tensor_indexes_shapes;
  int64_t tuple_index_len = SizeToLong(tuple_index.size());

  for (int64_t i = 0; i < std::min(dims, tuple_index_len); i++) {
    TensorIndex index = tuple_index[i];
    int64_t dim_size = data_shape[i];

    if (index.IsInteger()) {
      int64_t int_index = index.GetInteger();
      if (int_index >= dim_size || int_index < -dim_size) {
        MS_LOG(EXCEPTION) << "index " << int_index << " is out of bounds for dimension with size " << dim_size;
      }
      int_index = int_index % dim_size;
      TensorPtr tensor_index = std::make_shared<Tensor>(int_index);
      MS_EXCEPTION_IF_NULL(tensor_index);
      tuple_index_new.emplace_back(tensor_index);
      tensor_indexes.emplace_back(tensor_index);
      tensor_positions.emplace_back(i);
      tensor_indexes_shapes.emplace_back(tensor_index->shape());
    } else if (index.is_sequence()) {
      TensorIndex sequence_list = TensorIndex::SequenceToTensor(index, data_shape[i]);
      TensorPtr tensor_index = sequence_list.GetTensor();
      tuple_index_new.emplace_back(tensor_index);
      tensor_indexes.emplace_back(tensor_index);
      tensor_positions.emplace_back(i);
      tensor_indexes_shapes.emplace_back(tensor_index->shape());
    } else if (index.IsArray() || index.IsTensor()) {
      TensorPtr tensor_index;
      if (index.IsArray()) {
        tensor_index = TensorPy::MakeTensorOfNumpy(index.GetArray());
      } else {
        tensor_index = index.GetTensor();
      }

      if (tensor_index->data_type() != kNumberTypeInt32 && tensor_index->data_type() != kNumberTypeInt64) {
        MS_LOG(EXCEPTION) << "The tensor element in tuple index must be int type, but got "
                          << tensor_index->data_type();
      }
      tuple_index_new.emplace_back(tensor_index);
      tensor_indexes.emplace_back(tensor_index);
      tensor_positions.emplace_back(i);
      tensor_indexes_shapes.emplace_back(tensor_index->shape());
    } else if (index.IsSlice()) {
      Slice slice_info = Slice::NormalizeByDimSize(index.GetSlice(), dim_size);
      int64_t start = slice_info.start();
      int64_t stop = slice_info.stop();
      int64_t step = slice_info.step();

      std::vector<int64_t> slice_ele_list_index;
      for (int64_t j = start; j < stop; j += step) {
        slice_ele_list_index.emplace_back(j);
      }
      slice_shapes.emplace_back(SizeToLong(slice_ele_list_index.size()));
      tuple_index_new.emplace_back(std::make_shared<Tensor>(slice_ele_list_index));
    }
  }

  std::tuple<ShapeVector, ShapeVector, ShapeVector, int64_t> index_info =
    GenerateIndexInfoFromTupleOfMixedTensors(tensor_positions, tensor_indexes_shapes, slice_shapes, py::none());
  ShapeVector broadcast_shape = std::get<0>(index_info);
  ShapeVector index_tensor_new_shape = std::get<1>(index_info);
  ShapeVector final_shape = std::get<2>(index_info);
  int64_t fancy_position = std::get<3>(index_info);

  if (std::find(final_shape.begin(), final_shape.end(), 0) != final_shape.end() ||
      std::find(data_shape.begin(), data_shape.end(), 0) != data_shape.end()) {
    if (tuple_index_len < dims) {
      final_shape.insert(final_shape.end(), data_shape.begin() + tuple_index_len, data_shape.end());
    }
    data_transfer_type->emplace_back((int64_t)EmptyTensor);
    data_transfer_args->emplace_back(VectorToPyTuple(final_shape));
    return py::make_tuple(py::none(), VectorToPyTuple(*data_transfer_type), VectorToPyTuple(*data_transfer_args));
  }
  py::tuple final_index_tensors(tuple_index_new.size());
  int64_t slice_cnt = 0;

  py::module np = py::module::import("numpy");
  for (int64_t i = 0; i < SizeToLong(tuple_index_new.size()); i++) {
    if (std::find(tensor_positions.begin(), tensor_positions.end(), i) != tensor_positions.end()) {
      TensorIndex transform_tensor =
        TensorIndex::BroadCastTensor(broadcast_shape, final_shape, index_tensor_new_shape, tuple_index_new[i]);
      final_index_tensors[i] = transform_tensor.GetArray();
    } else {
      TensorIndex slice_index_tensor = TensorIndex::SliceToArray(tuple_index_new[i], final_shape, slice_cnt,
                                                                 broadcast_shape, slice_shapes, fancy_position);

      final_index_tensors[i] = slice_index_tensor.GetArray();
      slice_cnt += 1;
    }
  }
  data_transfer_type->emplace_back(GatherND);
  data_transfer_args->emplace_back(py::none());
  return py::make_tuple(TensorPy::MakeTensorOfNumpy(np.attr("stack")(final_index_tensors, -1)),
                        VectorToPyTuple(*data_transfer_type), VectorToPyTuple(*data_transfer_args));
}

// TensorIndexByTuple
static inline std::tuple<bool, ShapeVector, std::vector<TensorIndex>> GetExpandDimsInfo(
  const Tensor &tensor, const std::vector<TensorIndex> &index) {
  bool need_expand_dims = std::any_of(index.begin(), index.end(), [](auto &x) { return x.IsNone() || x.IsBoolean(); });
  if (!need_expand_dims) {
    return std::make_tuple(false, ShapeVector(), std::vector<TensorIndex>());
  }
  std::vector<TensorIndex> new_tuple_index;
  std::vector<int64_t> expand_dims_info;
  for (auto i = 0; i < SizeToLong(index.size()); i++) {
    if (index[i].IsNone()) {
      new_tuple_index.emplace_back(tensor::Slice());
      expand_dims_info.emplace_back(i);
    } else if (index[i].IsBoolean()) {
      MS_EXCEPTION_IF_CHECK_FAIL(index[i].GetBoolean(), "Bool element of tuple index must be 'True', but got 'False'.");
      new_tuple_index.emplace_back(std::make_shared<Tensor>(std::vector<int64_t>(0)));
      expand_dims_info.emplace_back(i);
    } else {
      new_tuple_index.emplace_back(index[i]);
    }
  }
  auto reshape_info = tensor.shape();
  for (auto dim : expand_dims_info) {
    reshape_info.insert(reshape_info.begin() + dim, 1);
  }

  return std::make_tuple(need_expand_dims, reshape_info, new_tuple_index);
}

static inline py::object TensorIndexByTuple(const tensor::Tensor &data,
                                            const std::vector<TensorIndex> &tensor_indexes) {
  std::vector<int64_t> data_transfer_type;
  std::vector<py::object> data_transfer_args;
  if (tensor_indexes.empty()) {
    return py::make_tuple(py::none(), py::make_tuple((int64_t)ByPass), py::make_tuple(py::none()));
  }
  ShapeVector data_shape = data.shape();
  std::vector<TensorIndex> new_tuple_indexes = TensorIndex::TransformEllipsisToSlice(data.shape(), tensor_indexes);
  std::tuple expand_dim_info = GetExpandDimsInfo(data, new_tuple_indexes);
  bool need_expand_dim = std::get<0>(expand_dim_info);
  if (need_expand_dim) {
    data_transfer_type.emplace_back(Reshape);
    data_shape = std::get<1>(expand_dim_info);
    data_transfer_args.emplace_back(py::cast(data_shape));
    new_tuple_indexes = std::get<2>(expand_dim_info);
  }
  constexpr int min_data_dim = 1;
  constexpr int max_data_dim = 8;
  int64_t data_dim = SizeToLong(data_shape.size());
  MS_EXCEPTION_IF_CHECK_FAIL(data_dim >= min_data_dim && data_dim <= max_data_dim,
                             "The input data's dim must in the range of " + std::to_string(min_data_dim) + "," +
                               std::to_string(max_data_dim) + " but got " + std::to_string(data_dim));

  bool normal_tuple = std::all_of(new_tuple_indexes.begin(), new_tuple_indexes.end(), [](auto &index_e) {
    return index_e.IsEllipsis() || index_e.IsInteger() || index_e.IsSlice();
  });
  if (normal_tuple) {
    std::tuple stride_slice_info = TensorIndex::GetStrideInfoFromTuple(data_shape, new_tuple_indexes);
    data_transfer_type.emplace_back(StrideSliceWithMask);
    std::vector<std::vector<int64_t>> stride_info = std::get<0>(stride_slice_info);
    std::vector<py::tuple> py_stride_info;
    std::transform(stride_info.begin(), stride_info.end(), std::back_inserter(py_stride_info),
                   [](auto &stride_info_i) { return VectorToPyTuple(stride_info_i); });
    std::vector<int64_t> mask_info = std::get<1>(stride_slice_info);
    data_transfer_args.emplace_back(py::make_tuple(VectorToPyTuple(py_stride_info), VectorToPyTuple(mask_info)));
    return py::make_tuple(py::none(), VectorToPyTuple(data_transfer_type), VectorToPyTuple(data_transfer_args));
  }
  return TensorGetitemByTuple(data_shape, new_tuple_indexes, &data_transfer_type, &data_transfer_args);
}

// TensorIndexByList
static inline py::object TensorIndexByList(const tensor::Tensor &data, const TensorIndex &tensor_index) {
  constexpr int min_data_dim = 1;
  constexpr int max_data_dim = 8;
  int64_t data_dim = data.DataDim();
  MS_EXCEPTION_IF_CHECK_FAIL(data_dim >= min_data_dim && data_dim <= max_data_dim,
                             "The input data's dim must in the range of " + std::to_string(min_data_dim) + "," +
                               std::to_string(max_data_dim) + " but got " + std::to_string(data_dim));

  bool use_gather = std::all_of(tensor_index.GetList().begin(), tensor_index.GetList().end(), [](auto &x) {
    if (py::isinstance<tensor::Tensor>(x)) {
      TensorPtr tensor_x = py::cast<TensorPtr>(x);
      MS_EXCEPTION_IF_NULL(tensor_x);
      return tensor_x->data_type() == kNumberTypeInt16 || tensor_x->data_type() == kNumberTypeInt32 ||
             tensor_x->data_type() == kNumberTypeInt64 || tensor_x->data_type() == kNumberTypeBool;
    }
    return py::isinstance<py::int_>(x) || py::isinstance<py::bool_>(x);
  });
  std::vector<int64_t> value_transfer_type;
  std::vector<py::object> value_transfer_args;
  if (use_gather) {
    MS_EXCEPTION_IF_CHECK_FAIL(data.shape().size() > 0, "DataShape of Tensor can not be empty when sed item by list");
    TensorIndex tuple_index = TensorIndex::SequenceToTensor(tensor_index, data.shape()[0]);
    MS_EXCEPTION_IF_CHECK_FAIL(!(tuple_index.IsBoolean() && tuple_index.GetBoolean() == false),
                               "When tensor is indexed by list, the list can't be empty.");
    return py::make_tuple(tuple_index.GetTensor(), py::make_tuple((int64_t)Gather), py::make_tuple(py::none()));
  }
  return TensorIndexByTuple(data, tensor_index.ExpandToVector());
}

// TensorIndexBySlice
static inline py::object TensorIndexBySlice(const tensor::Tensor &data, const TensorIndex &py_index) {
  constexpr int min_data_dim = 1;
  constexpr int max_data_dim = 8;
  int64_t data_dim = data.DataDim();
  MS_EXCEPTION_IF_CHECK_FAIL(data_dim >= min_data_dim && data_dim <= max_data_dim,
                             "The input data's dim must in the range of " + std::to_string(min_data_dim) + "," +
                               std::to_string(max_data_dim) + " but got " + std::to_string(data_dim));
  ShapeVector data_shape = data.shape();
  MS_EXCEPTION_IF_CHECK_FAIL(data.shape().size() > 0, "DataShape of Tensor can not be empty when sed item by slice");
  Slice slice_info = Slice::NormalizeByDimSize(py_index.GetSlice(), data_shape[0]);
  int64_t begin_mask = slice_info.start_init_by_none() ? 1 : 0;
  int64_t end_mask = slice_info.stop_init_by_none() ? 1 : 0;
  for (int64_t i = 0; i < data.DataDim() - 1; i++) {
    begin_mask += 2 << i;
    end_mask += 2 << i;
  }
  if (begin_mask != 0 || end_mask != 0) {
    py::tuple stride_info = py::make_tuple(py::make_tuple(slice_info.start()), py::make_tuple(slice_info.stop()),
                                           py::make_tuple(slice_info.step()));
    py::tuple mask_info = py::make_tuple(begin_mask, end_mask, 0);
    return py::make_tuple(py::none(), py::make_tuple((int64_t)StrideSliceWithMask),
                          py::make_tuple(py::make_tuple(stride_info, mask_info)));
  }
  return py::make_tuple(
    py::none(), py::make_tuple((int64_t)StrideSlice),
    py::make_tuple(py::make_tuple(py::make_tuple(slice_info.start()), py::make_tuple(slice_info.stop()),
                                  py::make_tuple(slice_info.step()))));
}

// TensorIndexByTensor
static inline py::object TensorIndexByTensor(const tensor::Tensor &data, const TensorPtr &index) {
  constexpr int min_data_dim = 0;
  constexpr int max_data_dim = 7;
  int64_t data_dim = data.DataDim();
  MS_EXCEPTION_IF_CHECK_FAIL(data_dim >= min_data_dim && data_dim <= max_data_dim,
                             "The input data's dim must in the range of " + std::to_string(min_data_dim) + "," +
                               std::to_string(max_data_dim) + " but got " + std::to_string(data_dim));

  MS_EXCEPTION_IF_NULL(index);
  MS_EXCEPTION_IF_CHECK_FAIL(
    CheckTypeIsInstance(index->data_type(), {kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt64}),
    "The tensor index must be int type, but got " + std::to_string(index->data_type()));
  return py::make_tuple(index, py::make_tuple((int64_t)Gather), py::make_tuple(py::none()));
}

// TensorIndexByNumber
static inline py::object TensorIndexByNumber(const tensor::Tensor &data, const int64_t &index) {
  constexpr int min_data_dim = 0;
  constexpr int max_data_dim = 7;
  int64_t data_dim = data.DataDim();
  MS_EXCEPTION_IF_CHECK_FAIL(data_dim >= min_data_dim && data_dim <= max_data_dim,
                             "The input data's dim must in the range of " + std::to_string(min_data_dim) + "," +
                               std::to_string(max_data_dim) + " but got " + std::to_string(data_dim));
  return py::make_tuple(std::make_shared<Tensor>(index), py::make_tuple((int64_t)Gather), py::make_tuple(py::none()));
}

// TensorIndexByBool
static inline py::object TensorIndexByBool(const tensor::Tensor &data, const bool &index) {
  constexpr int min_data_dim = 0;
  constexpr int max_data_dim = 7;
  int64_t data_dim = data.DataDim();
  MS_EXCEPTION_IF_CHECK_FAIL(data_dim >= min_data_dim && data_dim <= max_data_dim,
                             "The input data's dim must in the range of " + std::to_string(min_data_dim) + "," +
                               std::to_string(max_data_dim) + " but got " + std::to_string(data_dim));
  if (!index) {
    MS_LOG(EXCEPTION) << "When tensor is indexed by a bool object, the value only support 'True'.";
  }
  return py::make_tuple(py::none(), py::make_tuple((int64_t)ExpandDims), py::make_tuple(py::int_(0)));
}

py::object GetItemIndexInfo(const tensor::Tensor &data, const py::object &py_index, const py::bool_ &is_ascend) {
  TensorIndex::py_input_object_ = py_index;
  TensorIndex::is_ascend_ = is_ascend;
  bool invalid = !py::isinstance<Tensor>(py_index) && !py::isinstance<py::list>(py_index) &&
                 !py::isinstance<py::tuple>(py_index) && !py::isinstance<py::bool_>(py_index) &&
                 !py::isinstance<py::int_>(py_index) && !py::isinstance<py::slice>(py_index) &&
                 !py::isinstance<py::none>(py_index) && !py::isinstance<py::ellipsis>(py_index);
  if (invalid) {
    MS_LOG(EXCEPTION)
      << "Only support integers, slices(`:`), ellipsis(`...`), None, bool, tensor with int, list and tuple, but got "
      << py_index << "with type" << py_index.get_type();
  }
  TensorIndex index(py_index);
  if (index.IsTensor()) {
    return TensorIndexByTensor(data, index.GetTensor());
  }
  if (index.IsList()) {
    return TensorIndexByList(data, index);
  }
  if (index.IsTuple()) {
    return TensorIndexByTuple(data, index.ExpandToVector());
  }
  if (index.IsBoolean()) {
    return TensorIndexByBool(data, index.GetBoolean());
  }
  if (index.IsInteger()) {
    return TensorIndexByNumber(data, index.GetInteger());
  }
  if (index.IsSlice()) {
    return TensorIndexBySlice(data, index);
  }
  if (index.IsNone()) {
    return py::make_tuple(py::none(), py::make_tuple((int64_t)ExpandDims), py::make_tuple(py::int_(0)));
  }
  return py::make_tuple(py::none(), py::make_tuple((int64_t)ByPass), py::make_tuple(py::none()));
}

// ***********************************************get set_item info*******************************************

// SetTensorIndexByNumber
static inline py::object SetTensorIndexByNumber(const tensor::Tensor &data, const TensorIndex &tensor_index,
                                                const py::object &py_value) {
  std::tuple<int64_t, py::object, ShapeVector> value_transfer =
    GetValueTransferType(py_value, set_item_by_non_tensor, data, ShapeVector());
  std::vector<int64_t> value_transfer_type = {std::get<0>(value_transfer)};
  std::vector<py::object> value_transfer_args = {std::get<1>(value_transfer)};
  value_transfer_type.emplace_back(BroadCast);
  ShapeVector data_shape = data.shape();
  ShapeVector value_shape(data_shape.begin() + 1, data_shape.end());
  value_transfer_args.push_back(VectorToPyTuple<int64_t>(value_shape));
  if (data_shape.empty()) {
    MS_LOG(EXCEPTION) << "data_shape of tensor is empty";
  }
  int64_t dim_size = data_shape[0];
  int64_t index = tensor_index.GetInteger();
  if (index < -dim_size || index >= dim_size) {
    MS_LOG(EXCEPTION) << "index {index} is out of bounds for axis 0 with size {dim_size}";
  }
  TensorPtr new_index = std::make_shared<Tensor>();
  if (data.DataDim() < 3 && data_shape.back() <= 1024) {
    new_index = TensorIndex::IntToIndex(index, data_shape).GetTensor();
  } else {
    int64_t out_i = static_cast<int32_t>(index);
    new_index = std::make_shared<Tensor>(kNumberTypeInt32, ShapeVector({1, 1}), &out_i, 4);
    ShapeVector updates_shape = {1};
    updates_shape.insert(updates_shape.end(), data_shape.begin() + 1, data_shape.end());
    value_transfer_type.emplace_back(BroadCast);
    value_transfer_args.emplace_back(VectorToPyTuple(updates_shape));
  }
  return py::make_tuple(py::cast<tensor::TensorPtr>(new_index), VectorToPyTuple<int64_t>(value_transfer_type),
                        VectorToPyTuple<py::object>(value_transfer_args),
                        py::make_tuple(static_cast<int>(TensorScatterUpdate)), py::make_tuple(py::none()),
                        py::bool_(true));
}

// SetTensorIndexByTensor
static inline py::object SetTensorIndexByTensor(const tensor::Tensor &data, const TensorIndex &tensor_index,
                                                const py::object &py_value) {
  std::vector<int64_t> value_transfer_type;
  std::vector<py::object> value_transfer_args;

  ShapeVector data_shape = data.shape();
  py::module np = py::module::import("numpy");
  TensorPtr index;
  py::object np_index;
  if (tensor_index.IsArray()) {
    np_index = tensor_index.GetArray();
    index = TensorPy::MakeTensorOfNumpy(np_index);
  } else if (tensor_index.IsTensor()) {
    index = tensor_index.GetTensor();
    np_index = TensorPy::AsNumpy(*index);
  }
  MS_EXCEPTION_IF_NULL(np_index);
  ValueTransferType tensor_update_type = TensorScatterUpdate;
  bool special_for_parameters = false;
  if (py::isinstance<tensor::Tensor>(py_value) || py::isinstance<py::int_>(py_value) ||
      py::isinstance<py::float_>(py_value) || py::isinstance<py::bool_>(py_value)) {
    if (index->data_type() == kNumberTypeInt8 || index->data_type() == kNumberTypeInt16 ||
        index->data_type() == kNumberTypeInt32 || index->data_type() == kNumberTypeInt64) {
      ShapeVector index_shape = index->shape();
      if (index_shape.empty()) {
        np_index = np.attr("expand_dims")(np_index, -1);
        index_shape.emplace_back(1);
      }
      ShapeVector updates_shape = index_shape;
      updates_shape.insert(updates_shape.end(), data_shape.begin() + 1, data_shape.end());
      value_transfer_type.emplace_back(NumberToTensor);
      value_transfer_args.emplace_back(py::none());
      value_transfer_type.emplace_back(BroadCast);
      value_transfer_args.emplace_back(VectorToPyTuple(updates_shape));
      if (data_shape.empty()) {
        MS_LOG(EXCEPTION) << "data_shape of tensor is empty";
      }
      int64_t first_val = data_shape[0];
      np_index =
        np.attr("select")(np.attr("less")(np_index, -1), np.attr("add")(np_index, py::int_(first_val)), np_index);
      np_index = np.attr("expand_dims")(np_index, -1);
      index_shape.emplace_back(1);

      if (index_shape.size() < 2) {
        np_index = np.attr("expand_dims")(np_index, 0);
        value_transfer_type.emplace_back(ExpandDims);
        value_transfer_args.emplace_back(py::int_(0));
      }
      tensor_update_type = TensorScatterUpdate;

    } else if (index->data_type() == kNumberTypeBool) {
      ShapeVector index_shape = GeneratePaddingShape(index->shape(), data.DataDim());
      np_index = np.attr("broadcast_to")(np_index, VectorToPyTuple(data_shape));
      value_transfer_type.emplace_back(Cast);
      value_transfer_args.emplace_back(py::none());
      value_transfer_type.emplace_back(Reshape);
      value_transfer_args.emplace_back(VectorToPyTuple(index_shape));
      value_transfer_type.emplace_back(BroadCast);
      value_transfer_args.emplace_back(VectorToPyTuple(data_shape));
      tensor_update_type = Select;
    }
  } else if (py::isinstance<py::list>(py_value) || py::isinstance<py::tuple>(py_value)) {
    value_transfer_type.emplace_back(SequenceToTensor);
    value_transfer_args.emplace_back(py::int_(set_item_by_one_tensor));
    if (index->data_type() != kNumberTypeInt32 && index->data_type() != kNumberTypeInt64) {
      MS_LOG(EXCEPTION) << "The tensor index must be int type";
    }
    np_index = np.attr("expand_dims")(np_index, -1);
    tensor_update_type = TensorScatterUpdate;
  }
  TensorPtr new_index = TensorPy::MakeTensorOfNumpy(np_index);
  return py::make_tuple(new_index, VectorToPyTuple<int64_t>(value_transfer_type),
                        VectorToPyTuple<py::object>(value_transfer_args),
                        py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()),
                        py::bool_(special_for_parameters));
}

// SetTensorIndexByTuple
static inline py::array GenerateIndicesFromTupleOfTensor(const std::vector<TensorIndex> &tuple_index) {
  std::vector<ShapeVector> tensor_index_shape;
  std::vector<TensorPtr> tuple_index_vector;
  for (auto index : tuple_index) {
    TensorPtr index_tensor = TensorPy::MakeTensorOfNumpy(index.GetArray());
    MS_EXCEPTION_IF_NULL(index_tensor);
    tuple_index_vector.emplace_back(index_tensor);
    MS_EXCEPTION_IF_CHECK_FAIL(
      CheckTypeIsInstance(index_tensor->data_type(), {kNumberTypeInt16, kNumberTypeInt32, kNumberTypeInt64}),
      "Type of tuple_index should be int, but got " + std::to_string(index_tensor->data_type()));
  }
  std::transform(tuple_index_vector.begin(), tuple_index_vector.end(), std::back_inserter(tensor_index_shape),
                 [](TensorPtr &x) { return x->shape(); });
  ShapeVector broadcast_shape = BroadCastShape(tensor_index_shape);
  if (SizeToLong(broadcast_shape.size()) < 2) {
    broadcast_shape.insert(broadcast_shape.begin(), 1);
  }
  py::module np = py::module::import("numpy");
  std::vector<py::array> broadcast_tensors;
  std::transform(
    tuple_index.begin(), tuple_index.end(), std::back_inserter(broadcast_tensors),
    [&np, &broadcast_shape](auto &index) { return np.attr("broadcast_to")(index.GetArray(), broadcast_shape); });
  return np.attr("stack")(py::cast(broadcast_tensors), -1);
}

static inline bool UseCopySlice(const std::vector<TensorIndex> &indices, const int64_t &data_dims) {
  if (indices.size() >= 2 && data_dims >= 2) {
    bool valid = indices[0].IsInteger() && indices[1].IsSlice() && indices[1].GetSlice().step() == 1;
    return valid && std::all_of(indices.begin() + 2, indices.end(), [](TensorIndex x) {
             return x.IsSlice() && x.GetSlice().start_init_by_none() && x.GetSlice().stop_init_by_none() &&
                    x.GetSlice().step() == 1;
           });
  }
  return false;
}

static inline std::pair<std::vector<TensorIndex>, ShapeVector> RemoveExpandedDims(
  const std::vector<TensorIndex> &indices, const ShapeVector &data_shape, const ShapeVector &value_shape,
  std::vector<int64_t> *value_transfer_type, std::vector<py::object> *value_transfer_args, int64_t *idx_advanced,
  bool *by_pass) {
  // Removes expanded dimensions in tuple_index and value.
  int64_t tuple_index_size = SizeToLong(indices.size());
  int64_t cur_dim = 0;
  bool has_true = False;
  bool has_false = False;
  bool has_sequence = False;
  int64_t idx_tensor = -1;
  std::vector<bool> not_expanded_dim;
  std::vector<TensorIndex> indices_out;
  std::vector<ShapeVector> shapes;

  for (int64_t i = 0; i < tuple_index_size; i++) {
    TensorIndex v = indices[i];
    if (v.IsArray()) {
      MS_LOG(EXCEPTION) << "invalid index type";
    }
    TensorIndex index_out = TensorIndex::FormatIndex(v, data_shape, cur_dim);

    if (index_out.IsNone()) {
      not_expanded_dim.emplace_back(false);
    } else if (index_out.IsSlice()) {
      indices_out.emplace_back(index_out);
      not_expanded_dim.emplace_back(true);
      Slice slice_info = Slice::NormalizeByDimSize(v.GetSlice(), data_shape[cur_dim]);

      int64_t start = slice_info.start();
      int64_t stop = slice_info.stop();
      int64_t step = slice_info.step();
      has_false |= ((start - stop) * step > 0);
      cur_dim += 1;
    } else if (index_out.IsBoolean() || index_out.IsArray() || index_out.IsTensor()) {
      if (*idx_advanced == -1) {
        *idx_advanced = SizeToLong(not_expanded_dim.size());
      } else if (i - idx_tensor > 1) {
        *idx_advanced = 0;
      }
      idx_tensor = i;
      if (index_out.IsTensor() || index_out.IsArray()) {
        TensorPtr index_out_tensor;
        if (index_out.IsArray()) {
          index_out_tensor = TensorPy::MakeTensor(index_out.GetArray());
        } else {
          index_out_tensor = index_out.GetTensor();
        }
        MS_EXCEPTION_IF_NULL(index_out_tensor);
        index_out = TensorPy::AsNumpy(*index_out_tensor);
        if (index_out_tensor->DataDim() > 0) {
          has_sequence = True;
        }
        indices_out.emplace_back(index_out);
        shapes.emplace_back(index_out_tensor->shape());
        cur_dim += 1;
      } else {
        bool bool_index_out = index_out.GetBoolean();
        has_true |= bool_index_out;
        has_false |= !bool_index_out;
      }
    } else {
      MS_LOG(EXCEPTION) << "invalid index " << TensorIndex::py_input_object_ << " inner type is "
                        << index_out.GetType();
    }
  }

  ShapeVector broadcast_shape = BroadCastShape(shapes);
  if (has_false) {
    if (std::accumulate(broadcast_shape.begin(), broadcast_shape.end(), 1, std::multiplies<int>()) != 1) {
      MS_LOG(EXCEPTION) << "unable to broadcast indices";
    }
    *by_pass = true;
    return std::make_pair(indices_out, value_shape);
  }

  bool expand_true = has_true && !(has_false || has_sequence);
  int64_t tensor_index_ndim = SizeToLong(broadcast_shape.size());
  int64_t rem_ndim = SizeToLong(data_shape.size()) - cur_dim;
  RemNotExpandedDims(idx_advanced, expand_true, tensor_index_ndim, rem_ndim, &not_expanded_dim);
  if (indices_out.empty()) {
    indices_out = {TensorIndex(py::bool_(true))};
  }
  value_transfer_type->emplace_back(Reshape);
  ShapeVector reshape_info = FilterExpandedDims(value_shape, not_expanded_dim);
  value_transfer_args->emplace_back(py::cast(reshape_info));
  *by_pass = false;
  return std::make_pair(indices_out, reshape_info);
}

static inline py::array GenerateIndicesFromTuple(const ShapeVector &data_shape,
                                                 const std::vector<TensorIndex> &tuple_index,
                                                 const int64_t &py_fancy_position, bool *by_pass) {
  int64_t dims = SizeToLong(data_shape.size());
  std::vector<TensorPtr> tensor_indexes;
  std::vector<TensorPtr> tuple_index_new;
  std::vector<int64_t> slice_shapes;
  std::vector<int64_t> tensor_positions;
  std::vector<ShapeVector> tensor_indexes_shapes;
  for (int64_t i = 0; i < std::min(dims, SizeToLong(tuple_index.size())); i++) {
    TensorIndex index = tuple_index[i];
    int64_t dim_size = data_shape[i];

    if (index.IsInteger()) {
      int64_t int_index = index.GetInteger();
      if (int_index >= dim_size || int_index < -dim_size) {
        MS_LOG(EXCEPTION) << "index " << int_index << " is out of bounds for dimension with size " << dim_size;
      }
      int_index = int_index % dim_size;
      TensorPtr tensor_index = std::make_shared<Tensor>(int_index);
      MS_EXCEPTION_IF_NULL(tensor_index);
      tuple_index_new.emplace_back(tensor_index);
      tensor_indexes.emplace_back(tensor_index);
      tensor_positions.emplace_back(i);
      tensor_indexes_shapes.emplace_back(tensor_index->shape());
    } else if (index.is_sequence()) {
      TensorIndex sequence_list = TensorIndex::SequenceToTensor(index, data_shape[i]);
      TensorPtr tensor_index = sequence_list.GetTensor();
      tuple_index_new.emplace_back(tensor_index);
      tensor_indexes.emplace_back(tensor_index);
      tensor_positions.emplace_back(i);
      tensor_indexes_shapes.emplace_back(tensor_index->shape());
    } else if (index.IsArray() || index.IsTensor()) {
      TensorPtr tensor_index;
      if (index.IsArray()) {
        tensor_index = TensorPy::MakeTensorOfNumpy(index.GetArray());
      } else {
        tensor_index = index.GetTensor();
      }
      if (tensor_index->data_type() != kNumberTypeInt32 && tensor_index->data_type() != kNumberTypeInt64) {
        MS_LOG(EXCEPTION) << "The tensor element in tuple index must be int type, but got "
                          << tensor_index->data_type();
      }
      tuple_index_new.emplace_back(tensor_index);
      tensor_indexes.emplace_back(tensor_index);
      tensor_positions.emplace_back(i);
      tensor_indexes_shapes.emplace_back(tensor_index->shape());
    } else if (index.IsSlice()) {
      Slice slice_info = Slice::NormalizeByDimSize(index.GetSlice(), dim_size);
      int64_t start = slice_info.start();
      int64_t stop = slice_info.stop();
      int64_t step = slice_info.step();
      if ((start - stop) * step >= 0) {
        *by_pass = true;
      }
      std::vector<int64_t> slice_ele_list_index;
      for (int64_t j = start; j < stop; j += step) {
        slice_ele_list_index.emplace_back(j);
      }
      slice_shapes.emplace_back(SizeToLong(slice_ele_list_index.size()));
      tuple_index_new.emplace_back(std::make_shared<Tensor>(slice_ele_list_index));
    }
  }

  std::tuple<ShapeVector, ShapeVector, ShapeVector, int64_t> index_info =
    GenerateIndexInfoFromTupleOfMixedTensors(tensor_positions, tensor_indexes_shapes, slice_shapes, py_fancy_position);

  ShapeVector broadcast_shape = std::get<0>(index_info);

  ShapeVector index_tensor_new_shape = std::get<1>(index_info);

  ShapeVector final_shape = std::get<2>(index_info);

  int64_t fancy_position = std::get<3>(index_info);

  py::tuple final_index_tensors(tuple_index_new.size());

  int64_t slice_cnt = 0;
  py::module np = py::module::import("numpy");
  for (int64_t i = 0; i < SizeToLong(tuple_index_new.size()); i++) {
    if (std::find(tensor_positions.begin(), tensor_positions.end(), i) != tensor_positions.end()) {
      TensorIndex transform_tensor =
        TensorIndex::BroadCastTensor(broadcast_shape, final_shape, index_tensor_new_shape, tuple_index_new[i]);
      final_index_tensors[i] = transform_tensor.GetArray();
    } else {
      TensorIndex slice_index_tensor = TensorIndex::SliceToArray(tuple_index_new[i], final_shape, slice_cnt,
                                                                 broadcast_shape, slice_shapes, fancy_position);
      final_index_tensors[i] = slice_index_tensor.GetArray();
      slice_cnt += 1;
    }
  }
  return np.attr("stack")(final_index_tensors, -1);
}

static inline py::object TensorSetitemByTupleWithTensor(const ShapeVector &data_shape,
                                                        const std::vector<TensorIndex> &indices,
                                                        const ShapeVector &value_shape,
                                                        std::vector<int64_t> *value_transfer_type,
                                                        std::vector<py::object> *value_transfer_args) {
  std::vector<TensorIndex> new_indices = TensorIndex::TransformEllipsisToSlice(data_shape, indices);
  ValueTransferType tensor_update_type = TensorScatterUpdate;
  if (UseCopySlice(new_indices, SizeToLong(data_shape.size())) && TensorIndex::is_ascend_) {
    Slice slice_info = Slice::NormalizeByDimSize(new_indices[1].GetSlice(), data_shape[1]);
    int64_t dim1_start = slice_info.start();
    int64_t dim1_stop = slice_info.stop();
    if (dim1_stop - dim1_start <= 0) {
      tensor_update_type = ByPass;
      return py::make_tuple(
        py::none(), VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
        py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()), py::bool_(false));
    }
    int64_t dim0_start =
      new_indices[0].GetInteger() >= 0 ? new_indices[0].GetInteger() : new_indices[0].GetInteger() + data_shape[0];
    py::tuple start = py::make_tuple(dim0_start, dim1_start);
    py::tuple stop = py::make_tuple(dim0_start + 1, dim1_stop);
    py::tuple step = py::make_tuple(1, 1);

    ShapeVector new_value_shape = {dim1_stop - dim1_start};
    new_value_shape.insert(new_value_shape.end(), data_shape.begin() + 2, data_shape.end());
    value_transfer_type->emplace_back(BroadCast);
    value_transfer_args->emplace_back(VectorToPyTuple(new_value_shape));
    value_transfer_type->emplace_back(Cast);
    value_transfer_args->emplace_back(py::none());
    tensor_update_type = CopySlice;
    return py::make_tuple(py::none(), VectorToPyTuple<int64_t>(*value_transfer_type),
                          VectorToPyTuple<py::object>(*value_transfer_args),
                          py::make_tuple(static_cast<int>(tensor_update_type)),
                          py::make_tuple(py::make_tuple(start, stop, step)), py::bool_(false));
  }
  int64_t idx_advanced = -1;
  bool by_pass = false;
  std::pair<std::vector<TensorIndex>, ShapeVector> tuple_index_info = RemoveExpandedDims(
    indices, data_shape, value_shape, value_transfer_type, value_transfer_args, &idx_advanced, &by_pass);
  std::vector<TensorIndex> new_tuple_index = tuple_index_info.first;
  ShapeVector new_value_shape = tuple_index_info.second;

  if (by_pass) {
    tensor_update_type = ByPass;
    return py::make_tuple(
      py::none(), VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
      py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()), py::bool_(false));
  }
  if (new_tuple_index.size() == 1) {
    tensor_update_type = ReSetItemByIndex;
    return py::make_tuple(new_tuple_index[0].GetArray(), VectorToPyTuple<int64_t>(*value_transfer_type),
                          VectorToPyTuple<py::object>(*value_transfer_args),
                          py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()),
                          py::bool_(false));
  }

  TensorPtr output_index;
  if (std::all_of(new_tuple_index.begin(), new_tuple_index.end(), [](TensorIndex &x) { return x.IsArray(); })) {
    output_index = TensorPy::MakeTensorOfNumpy(GenerateIndicesFromTupleOfTensor(new_tuple_index));
  } else {
    by_pass = false;
    output_index =
      TensorPy::MakeTensorOfNumpy(GenerateIndicesFromTuple(data_shape, new_tuple_index, idx_advanced, &by_pass));
    if (by_pass) {
      tensor_update_type = ByPass;
      return py::make_tuple(
        py::none(), VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
        py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()), py::bool_(false));
    }
  }
  tensor_update_type = TensorScatterUpdate;

  value_transfer_type->emplace_back(Cast);
  value_transfer_args->emplace_back(py::make_tuple());
  ShapeVector updates_shape(output_index->shape().begin(), output_index->shape().end() - 1);

  if (output_index->shape().back() < SizeToLong(data_shape.size())) {
    updates_shape.insert(updates_shape.end(), data_shape.begin() + output_index->shape().back(), data_shape.end());
  }

  if (updates_shape != new_value_shape) {
    value_transfer_type->emplace_back(BroadCast);
    value_transfer_args->emplace_back(VectorToPyTuple(updates_shape));
  }

  return py::make_tuple(
    output_index, VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
    py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()), py::bool_(false));
}

// SetTensorIndexByTuple
static inline py::object SetTensorIndexByTuple(const tensor::Tensor &data, const TensorIndex &py_index,
                                               const py::object &py_value) {
  if (!py::isinstance<py::int_>(py_value) && !py::isinstance<py::float_>(py_value) &&
      !py::isinstance<py::bool_>(py_value) && !py::isinstance<tensor::Tensor>(py_value)) {
    MS_LOG(EXCEPTION) << "only support int_, float_, bool_, Tensor as value, but got " << py_value.get_type();
  }

  std::tuple<int64_t, py::object, ShapeVector> value_transfer =
    GetValueTransferType(py_value, set_item_by_non_tensor, data, ShapeVector());
  std::vector<int64_t> value_transfer_type = {std::get<0>(value_transfer)};
  std::vector<py::object> value_transfer_args = {std::get<1>(value_transfer)};
  ShapeVector value_transfer_shape = {std::get<2>(value_transfer)};

  ShapeVector data_shape = data.shape();
  if (py::isinstance<py::int_>(py_value) || py::isinstance<py::float_>(py_value) ||
      py::isinstance<py::bool_>(py_value)) {
    TensorIndex index = TensorIndex::UnpackTuple(py_index);
    std::vector<TensorIndex> index_list = index.ExpandToVector();
    return TensorSetitemByTupleWithTensor(data_shape, index_list, value_transfer_shape, &value_transfer_type,
                                          &value_transfer_args);
  }
  std::vector<TensorIndex> index_list = py_index.ExpandToVector();
  return TensorSetitemByTupleWithTensor(data_shape, index_list, value_transfer_shape, &value_transfer_type,
                                        &value_transfer_args);
}

// SetTensorIndexBySlice
static inline py::object TensorSetitemBySliceWithTensor(const ShapeVector &data_shape, const TensorIndex &slice_index,
                                                        std::vector<int64_t> *value_transfer_type,
                                                        std::vector<py::object> *value_transfer_args) {
  ValueTransferType tensor_update_type = ByPass;
  if (slice_index.GetSlice().step() == 1 && TensorIndex::is_ascend_) {
    MS_EXCEPTION_IF_CHECK_FAIL(data_shape.size() > 0, "DataShape of Tensor can not be empty when sed item");
    Slice slice_info = Slice::NormalizeByDimSize(slice_index.GetSlice(), data_shape[0]);
    int64_t start = slice_info.start();
    int64_t stop = slice_info.stop();
    int64_t step = slice_info.step();
    int64_t dim0_size = stop - start;
    if (dim0_size <= 0) {
      tensor_update_type = ByPass;
      return py::make_tuple(
        py::none(), VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
        py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()), py::bool_(false));
    }
    ShapeVector value_shape = {dim0_size};
    value_shape.insert(value_shape.end(), data_shape.begin() + 1, data_shape.end());
    value_transfer_type->emplace_back(BroadCast);
    value_transfer_args->emplace_back(VectorToPyTuple(value_shape));
    value_transfer_type->emplace_back(Cast);
    value_transfer_args->emplace_back(py::none());
    tensor_update_type = CopySlice;
    return py::make_tuple(
      py::none(), VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
      py::make_tuple(static_cast<int>(tensor_update_type)),
      py::make_tuple(py::make_tuple(py::make_tuple(start), py::make_tuple(stop), py::make_tuple(step))),
      py::bool_(false));
  }
  TensorIndex indices = TensorIndex::SliceToArray(slice_index, data_shape);

  if (indices.IsBoolean()) {
    tensor_update_type = ByPass;
    return py::make_tuple(indices.GetBoolean(), VectorToPyTuple<int64_t>(*value_transfer_type),
                          VectorToPyTuple<py::object>(*value_transfer_args),
                          py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()),
                          py::bool_(false));
  }
  tensor_update_type = TensorScatterUpdate;
  value_transfer_type->emplace_back(BroadCast);
  TensorPtr indices_tensor = TensorPy::MakeTensorOfNumpy(indices.GetArray());
  MS_EXCEPTION_IF_NULL(indices_tensor);
  ShapeVector broad_cast_shape(indices_tensor->shape().begin(), indices_tensor->shape().end() - 1);
  value_transfer_args->emplace_back(VectorToPyTuple(broad_cast_shape));
  value_transfer_type->emplace_back(Cast);
  value_transfer_args->emplace_back(py::none());

  return py::make_tuple(
    indices_tensor, VectorToPyTuple<int64_t>(*value_transfer_type), VectorToPyTuple<py::object>(*value_transfer_args),
    py::make_tuple(static_cast<int>(tensor_update_type)), py::make_tuple(py::none()), py::bool_(false));
}

static inline py::object SetTensorIndexBySlice(const tensor::Tensor &data, const TensorIndex &tensor_index,
                                               const py::object &py_value) {
  if (!py::isinstance<py::int_>(py_value) && !py::isinstance<py::float_>(py_value) &&
      !py::isinstance<py::bool_>(py_value) && !py::isinstance<tensor::Tensor>(py_value)) {
    MS_LOG(EXCEPTION) << "only support int_, float_, bool_, Tensor as value, but got " << py_value.get_type();
  }
  std::tuple<int64_t, py::object, ShapeVector> =
    GetValueTransferType(py_value, set_item_by_non_tensor, data, ShapeVector());
  std::vector<int64_t> value_transfer_type = {std::get<0>(value_transfer)};
  std::vector<py::object> value_transfer_args = {std::get<1>(value_transfer)};

  ShapeVector data_shape = data.shape();
  if (py::isinstance<py::int_>(py_value) || py::isinstance<py::float_>(py_value) ||
      py::isinstance<py::bool_>(py_value)) {
    return TensorSetitemBySliceWithTensor(data_shape, tensor_index, &value_transfer_type, &value_transfer_args);
  }
  return TensorSetitemBySliceWithTensor(data_shape, tensor_index, &value_transfer_type, &value_transfer_args);
}

py::object SetItemIndexInfo(const tensor::Tensor &data, const py::object &py_index, const py::object &py_value,
                            const py::bool_ &is_ascend) {
  CheckSetItemIndex(data, py_index, py_value);
  TensorIndex::py_input_object_ = py_index;
  TensorIndex::is_ascend_ = is_ascend;
  TensorIndex index = TensorIndex(py_index);
  if (index.IsList()) {
    index = TensorIndex::FormatList(index, data.shape()[0]);
  }
  if (index.IsInteger()) {
    return SetTensorIndexByNumber(data, index, py_value);
  }
  if (index.IsTensor()) {
    return SetTensorIndexByTensor(data, index, py_value);
  }
  if (index.IsTuple()) {
    return SetTensorIndexByTuple(data, index, py_value);
  }
  if (index.IsSlice()) {
    return SetTensorIndexBySlice(data, index, py_value);
  }
  if (index.IsNone() || index.IsEllipsis()) {
    return py::make_tuple(index, py::make_tuple((int64_t)ByPass), py::make_tuple(py::none()),
                          py::make_tuple(static_cast<int>(SetItemByEllipsis)), py::make_tuple(py::none()),
                          py::bool_(false));
  }
  if (index.IsBoolean()) {
    return py::make_tuple(index, py::make_tuple((int64_t)ByPass), py::make_tuple(py::none()),
                          py::make_tuple(static_cast<int>(SetItemByBool)), py::make_tuple(py::none()),
                          py::bool_(false));
  }
  return py::none();
}

}  // namespace tensor
}  // namespace mindspore
