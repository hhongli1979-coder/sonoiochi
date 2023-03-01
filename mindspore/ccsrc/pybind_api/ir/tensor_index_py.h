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

#ifndef MINDSPORE_CCSRC_UTILS_TENSOR_INDEX_PY_H_
#define MINDSPORE_CCSRC_UTILS_TENSOR_INDEX_PY_H_

#include <tuple>
#include <algorithm>
#include <limits>
#include <utility>
#include <vector>
#include "pybind11/numpy.h"
#include "ir/map_tensor.h"
#include "pybind_api/ir/tensor_py.h"

namespace py = pybind11;

namespace mindspore {
using tensor::TensorPy;
//
// Tensor index python adapter.
//
namespace tensor {

enum class TensorIndexType { None = 0, Ellipsis, Integer, Boolean, Slice, Tensor, List, Tuple, Array };
const int64_t INDEX_MAX = std::numeric_limits<int64_t>::max();
struct Slice final {
 public:
  Slice(std::optional<int64_t> start_index = std::nullopt, std::optional<int64_t> stop_index = std::nullopt,
        std::optional<int64_t> step_index = std::nullopt, std::optional<int64_t> dim_size = std::nullopt) {
    if (!dim_size.has_value()) {
      dim_size_ = INDEX_MAX;
    } else {
      dim_size_ = dim_size.value();
    }
    if (!step_index.has_value()) {
      step_ = 1;
    } else {
      step_ = step_index.value();
      MS_EXCEPTION_IF_CHECK_FAIL(step_ != 0, "slice step cannot be zero");
      if (step_ < -INDEX_MAX) step_ = -INDEX_MAX;
    }
    start_ = NormalizeIndex(start_index, step_, dim_size_);
    stop_ = NormalizeIndex(stop_index, -step_, dim_size_);
    start_init_by_none_ = !start_index.has_value();
    stop_init_by_none_ = !stop_index.has_value();
  }

  static inline int64_t GetTensorData(const TensorPtr &tensor) {
    MS_EXCEPTION_IF_NULL(tensor);
    int64_t tensor_value = 0;
    if (tensor->data_type() == kNumberTypeInt32) {
      tensor_value = *reinterpret_cast<int32_t *>(tensor->data_c());
    } else if (tensor->data_type() == kNumberTypeInt64) {
      tensor_value = *reinterpret_cast<int64_t *>(tensor->data_c());
    }
    return tensor_value;
  }

  Slice(const py::object &start_index, const py::object &stop_index, const py::object &step_index) {
    dim_size_ = INDEX_MAX;
    if (py::isinstance<TensorPtr>(step_index)) {
      TensorPtr step_tensor = step_index.cast<TensorPtr>();
      MS_EXCEPTION_IF_NULL(step_tensor);
      if (step_tensor->data_type() == kMetaTypeNone) {
        step_ = 1;
      } else {
        step_ = GetTensorData(step_tensor);
      }
    } else if (py::isinstance<py::none>(step_index)) {
      step_ = 1;
    } else if (py::isinstance<py::int_>(step_index)) {
      step_ = step_index.cast<int64_t>();
      MS_EXCEPTION_IF_CHECK_FAIL(step_ != 0, "slice step cannot be zero");
      if (step_ < -INDEX_MAX) step_ = -INDEX_MAX;
    }
    start_ = NormalizeIndex(start_index, step_, dim_size_);
    stop_ = NormalizeIndex(stop_index, -step_, dim_size_);
    stop_init_by_none_ = InitByNone(stop_index);
    start_init_by_none_ = InitByNone(start_index);
  }

  inline int64_t start() const { return start_; }

  inline bool start_init_by_none() const { return start_init_by_none_; }

  inline bool stop_init_by_none() const { return stop_init_by_none_; }

  inline int64_t stop() const { return stop_; }

  inline int64_t step() const { return step_; }
  inline int64_t dim_size() const { return dim_size_; }

  static inline Slice NormalizeByDimSize(const Slice &slice, const int64_t &dim_size) {
    return Slice(std::min(slice.start(), dim_size), std::min(slice.stop(), dim_size), slice.step(),
                 std::min(slice.dim_size(), dim_size));
  }

 private:
  int64_t start_;
  int64_t stop_;
  int64_t step_;
  int64_t dim_size_;
  bool start_init_by_none_;
  bool stop_init_by_none_;

  inline int64_t NormalizeIndex(std::optional<int64_t> index, const int64_t &step, const int64_t &dim_size) {
    if (!index.has_value()) {
      return step > 0 ? 0 : dim_size;
    }
    int64_t new_index = index.value();
    if (new_index < 0) {
      return new_index < -dim_size ? 0 : new_index % dim_size;
    }
    return new_index < dim_size ? new_index : dim_size;
  }

  inline int64_t NormalizeIndex(const TensorPtr &index, const int64_t &step, const int64_t &dim_size) {
    MS_EXCEPTION_IF_NULL(index);
    if (index->data_type() == kMetaTypeNone) {
      return step > 0 ? 0 : dim_size;
    }
    int64_t new_index = GetTensorData(index);
    if (new_index < 0) {
      return new_index < -dim_size ? 0 : new_index % dim_size;
    }
    return new_index < dim_size ? new_index : dim_size;
  }

  inline bool InitByNone(const py::object &index) {
    if (py::isinstance<Tensor>(index)) {
      TensorPtr tensor_index = index.cast<TensorPtr>();
      MS_EXCEPTION_IF_NULL(tensor_index);
      return tensor_index->data_type() == kMetaTypeNone;
    } else if (py::isinstance<py::none>(index)) {
      return true;
    }
    return false;
  }

  inline int64_t NormalizeIndex(const py::object &index, const int64_t &step, const int64_t &dim_size) {
    int64_t normalized_index = 0;
    if (py::isinstance<Tensor>(index)) {
      TensorPtr tensor_index = index.cast<TensorPtr>();
      normalized_index = NormalizeIndex(tensor_index, step, dim_size);
    } else if (py::isinstance<py::int_>(index)) {
      normalized_index = NormalizeIndex(index.cast<int64_t>(), step, dim_size);
    } else if (py::isinstance<py::none>(index)) {
      normalized_index = step > 0 ? 0 : dim_size;
    } else {
      MS_LOG(EXCEPTION) << "Slice index type must be int, tensor or none.";
    }
    return normalized_index;
  }
};

class TensorIndex final {
 public:
  // Case 1: `at::indexing::None`
  explicit TensorIndex(py::none) : type_(TensorIndexType::None) {}

  // Case 2: "..." / `at::indexing::Ellipsis`
  explicit TensorIndex(py::ellipsis) : type_(TensorIndexType::Ellipsis) {}

  // Case 3: Integer value
  explicit TensorIndex(int64_t integer) : integer_(integer), type_(TensorIndexType::Integer) {}
  explicit TensorIndex(int integer) : TensorIndex((int64_t)integer) {}
  explicit TensorIndex(py::int_ integer) : TensorIndex(integer.cast<int64_t>()) {}

  // Case 4: Boolean value
  template <class T, class = typename std::enable_if<std::is_same<bool, T>::value>::type>
  explicit TensorIndex(T boolean) : boolean_(boolean), type_(TensorIndexType::Boolean) {}
  explicit TensorIndex(py::bool_ boolean) : TensorIndex(py::cast<bool>(boolean)) {}

  // Case 5: Slice represented in `at::indexing::Slice` form
  explicit TensorIndex(Slice slice) : slice_(std::move(slice)), type_(TensorIndexType::Slice) {}
  explicit TensorIndex(py::slice py_slice)
      : TensorIndex(Slice(py_slice.attr("start"), py_slice.attr("stop"), py_slice.attr("step"))) {}

  // Case 6: Tensor value
  explicit TensorIndex(TensorPtr tensor) : tensor_(std::move(tensor)), type_(TensorIndexType::Tensor) {}
  explicit TensorIndex(py::array py_array) : array_(std::move(py_array)), type_(TensorIndexType::Array) {}

  // Case 7: Sequence value
  explicit TensorIndex(py::list py_list) : list_(std::move(py_list)), type_(TensorIndexType::List) {}
  explicit TensorIndex(py::tuple py_tuple) : tuple_(std::move(py_tuple)), type_(TensorIndexType::Tuple) {}

  explicit TensorIndex(py::handle py_object) {
    if (py::isinstance<py::list>(py_object)) {
      this->list_ = py_object.cast<py::list>();
      this->type_ = TensorIndexType::List;
    } else if (py::isinstance<py::int_>(py_object)) {
      this->integer_ = py_object.cast<py::int_>();
      this->type_ = TensorIndexType::Integer;
    } else if (py::isinstance<tensor::Tensor>(py_object)) {
      this->tensor_ = py_object.cast<tensor::TensorPtr>();
      this->type_ = TensorIndexType::Tensor;
    } else if (py::isinstance<py::tuple>(py_object)) {
      this->tuple_ = py_object.cast<py::tuple>();
      this->type_ = TensorIndexType::Tuple;
    } else if (py::isinstance<py::slice>(py_object)) {
      this->slice_ = std::move(TensorIndex(py_object.cast<py::slice>()).slice_);
      this->type_ = TensorIndexType::Slice;
    } else if (py::isinstance<py::ellipsis>(py_object)) {
      this->type_ = TensorIndexType::Ellipsis;
    } else if (py::isinstance<py::none>(py_object)) {
      this->type_ = TensorIndexType::None;
    } else if (py::isinstance<py::array>(py_object)) {
      this->array_ = py_object.cast<py::array>();
      this->type_ = TensorIndexType::Array;
    }
  }

  inline bool IsNone() const { return type_ == TensorIndexType::None; }

  inline bool IsEllipsis() const { return type_ == TensorIndexType::Ellipsis; }

  inline bool IsInteger() const { return type_ == TensorIndexType::Integer; }

  inline int64_t GetInteger() const { return integer_; }

  inline bool IsBoolean() const { return type_ == TensorIndexType::Boolean; }

  inline bool GetBoolean() const { return boolean_; }

  inline bool IsSlice() const { return type_ == TensorIndexType::Slice; }

  inline const Slice &GetSlice() const { return slice_; }

  inline bool IsTensor() const { return type_ == TensorIndexType::Tensor; }

  inline const TensorPtr &GetTensor() const { return tensor_; }

  inline bool IsList() const { return type_ == TensorIndexType::List; }

  inline const py::list &GetList() const { return list_; }

  inline bool IsTuple() const { return type_ == TensorIndexType::Tuple; }

  inline const py::tuple &GetTuple() const { return tuple_; }

  inline bool is_sequence() const { return IsList() || IsTuple(); }

  inline const py::array &GetArray() const { return array_; }

  inline bool IsArray() const { return type_ == TensorIndexType::Array; }

  inline const TensorIndexType &GetType() const { return type_; }
  // static inline const py::handle &PyInputObject() { return py_input_object_; }

  // This is the c++ version of sequence_to_index in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_constexpr_utils.py"
  // Transforms sequence to tensor.
  static inline TensorIndex SequenceToTensor(const TensorIndex &tensor_index, const int64_t &dim_size) {
    return tensor_index.type_ == TensorIndexType::List ? SequenceToTensor<py::list>(tensor_index.list_, dim_size)
                                                       : SequenceToTensor<py::tuple>(tensor_index.tuple_, dim_size);
  }

  // This is the c++ version of format_tuple_indices in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_compile_utils.py"
  // Format tuple indices by unpacking high-dimension tuple and removing expand
  // dimension signs(Bool and None).
  static inline TensorIndex UnpackTuple(const TensorIndex &tensor_index) {
    return tensor_index.type_ == TensorIndexType::List ? UnpackTuple<py::list>(tensor_index.list_)
                                                       : UnpackTuple<py::tuple>(tensor_index.tuple_);
  }

  // This is the c++ version of format_list_indices in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_compile_utils.py"
  // Convert list indices to array or list indices based on its contents.
  static inline TensorIndex FormatList(const TensorIndex &tensor_index, const int64_t &length) {
    bool transform_to_array = std::all_of(tensor_index.list_.begin(), tensor_index.list_.end(), [](auto &x) {
      if (py::isinstance<tensor::TensorPtr>(x)) {
        TensorPtr tensor_x = py::cast<TensorPtr>(x);
        MS_EXCEPTION_IF_NULL(tensor_x);
        return tensor_x->data_type() == kNumberTypeInt32 || tensor_x->data_type() == kNumberTypeInt64 ||
               tensor_x->data_type() == kNumberTypeBool;
      }
      return py::isinstance<py::int_>(x) || py::isinstance<py::bool_>(x);
    });
    if (transform_to_array) {
      return SequenceToTensor<py::list>(tensor_index.list_, length);
    }
    return TensorIndex(DeepList(tensor_index.list_, length).cast<py::tuple>());
  }

  // This is the c++ version of format_index in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_compile_utils.py"
  // Converts advanced index into array
  static TensorIndex FormatIndex(const TensorIndex &idx, const ShapeVector &data_shape, const int64_t &cur_dim);

  // Expand tuple TensorIndex to std::vector<TensorIndex>
  inline std::vector<TensorIndex> ExpandToVector() const {
    std::vector<TensorIndex> output;
    output.reserve(tuple_.size());
    for (auto const &e : tuple_) {
      output.emplace_back(TensorIndex(e));
    }
    return output;
  }

  // This is the c++ version of slice2indices in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_constexpr_utils.py"
  // Converts slice index into array
  static TensorIndex SliceToArray(const TensorIndex &tensor_index, const ShapeVector &shape);

  // This is the c++ version of convert_slice_to_tensor in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_compile_utils.py"
  // Converts slice index into array
  static TensorIndex SliceToArray(const TensorPtr &index, const ShapeVector &final_shape, const int64_t &slice_cnt,
                                  const ShapeVector &broadcast_shape, const ShapeVector &slice_shape,
                                  const int64_t &fancy_position);

  // This is the c++ version of _transform_indexing_tensor in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_compile_utils.py"
  //  BroadCast tensor to the required
  static TensorIndex BroadCastTensor(const ShapeVector &broadcast_shape, const ShapeVector &final_shape,
                                     const ShapeVector &new_shape, const TensorPtr &item);

  // This is the c++ version of _transform_ellipsis_to_slice in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_compile_utils.py"
  // Converts slice index into array
  static std::vector<TensorIndex> TransformEllipsisToSlice(const ShapeVector &data_shape,
                                                           const std::vector<TensorIndex> &indices);

  // This is the c++ version of get_stride_info_from_tuple in
  // "mindspore/python/mindspore/ops/composite/multitype_ops/_constexpr_utils.py"
  // Get stride info from a tuple
  static inline std::tuple<std::vector<std::vector<int64_t>>, std::vector<int64_t>> GetStrideInfoFromTuple(
    const ShapeVector &data_shape, const std::vector<TensorIndex> &tuple_index);

  static inline TensorIndex IntToIndex(const int64_t &i, const ShapeVector &shape);
  static py::handle py_input_object_;
  static bool is_ascend_;

 private:
  int64_t integer_;
  bool boolean_;
  Slice slice_;
  TensorPtr tensor_;
  py::array array_;
  py::list list_;
  py::tuple tuple_;
  TensorIndexType type_;

  static inline py::object CheckRange(const py::object &x, const int64_t &dim_size) {
    if (py::isinstance<py::int_>(x)) {
      int64_t temp_x = x.cast<int64_t>();
      if (temp_x >= dim_size || temp_x < -dim_size) {
        MS_LOG(EXCEPTION) << "index {x} is out of bounds for dimension with size";
      }
      return py::int_(temp_x % dim_size);
    }
    return x;
  }

  static inline py::object DeepList(const py::object &array_like, const int64_t &dim_size) {
    py::object new_array_like = CheckRange(array_like, dim_size);
    if (py::isinstance<py::list>(array_like) || py::isinstance<py::tuple>(array_like)) {
      py::list list_array_like = array_like.cast<py::list>();
      for (int64_t i = 0; i < SizeToLong(list_array_like.size()); i++) {
        list_array_like[i] = DeepList(list_array_like[i], dim_size);
      }
      return list_array_like;
    }
    return new_array_like;
  }

  static inline py::object DeepTensorToNdArray(const py::object &array_like) {
    if (py::isinstance<tensor::Tensor>(array_like)) {
      return TensorPy::AsNumpy(*array_like.cast<tensor::TensorPtr>());
    }
    if (py::isinstance<py::tuple>(array_like)) {
      py::list new_array_like_vector = array_like.cast<py::list>();
      for (int64_t i = 0; i < SizeToLong(new_array_like_vector.size()); i++) {
        new_array_like_vector[i] = DeepTensorToNdArray(new_array_like_vector[i]);
      }
      return new_array_like_vector;
    }
    return array_like;
  }

  static inline py::array MakeNdArray(const py::object &a, const int64_t &dim_size) {
    if (!py::isinstance<py::list>(a) && !py::isinstance<py::tuple>(a) && !py::isinstance<py::int_>(a) &&
        !py::isinstance<py::float_>(a) && !py::isinstance<py::bool_>(a)) {
      MS_LOG(EXCEPTION) << "Input data must be `int`, `float`, `bool`, `list` or `tuple` but got " << a.get_type();
    }
    py::object new_array = CheckRange(a, dim_size);
    if (py::isinstance<py::list>(new_array) || py::isinstance<py::tuple>(new_array)) {
      new_array = DeepList(new_array, dim_size);
      new_array = DeepTensorToNdArray(new_array);
    }
    return new_array;
  }

  template <typename T>
  static inline TensorIndex SequenceToTensor(const T &sequence, const int64_t &dim_size) {
    if (sequence.empty()) {
      return TensorIndex(py::bool_(false));
    }
    if (std::all_of(sequence.begin(), sequence.end(), [](auto &x) { return py::isinstance<py::bool_>(x); })) {
      int64_t seq_size = SizeToLong(sequence.size());
      MS_EXCEPTION_IF_CHECK_FAIL(seq_size == dim_size, "dimension is " + std::to_string(dim_size) +
                                                         " but corresponding boolean dimension is " +
                                                         std::to_string(seq_size));
      py::list new_range_dim_size;
      for (int64_t i = 0; i < dim_size; i++) {
        if (py::isinstance<bool>(sequence[i]) && py::cast<bool>(sequence[i]) == True) {
          new_range_dim_size.append(py::int_(i));
        }
      }
      if (new_range_dim_size.empty()) {
        return TensorIndex(py::bool_(false));
      }
      return TensorIndex(TensorPy::MakeTensorOfNumpy(MakeNdArray(new_range_dim_size, dim_size)));
    }
    py::array output = MakeNdArray(sequence, dim_size);
    if (output.dtype() == pybind11::dtype("object")) {
      MS_LOG(EXCEPTION) << "Sequence as indices must have the same size across all dimensions and elements must be "
                           "integer (or boolean) type";
    }
    return TensorIndex(TensorPy::MakeTensorOfNumpy(output));
  }

  static inline py::object Unpack(const py::object &x) {
    if (py::isinstance<py::tuple>(x)) {
      if (x.cast<py::tuple>().size() == 1) {
        return Unpack(x[0]);
      }
    }
    if (py::isinstance<py::list>(x)) {
      if (x.cast<py::list>().size() == 1) {
        return Unpack(x[0]);
      }
    }
    return x;
  }

  template <typename T>
  static inline TensorIndex UnpackTuple(const T &sequence) {
    py::tuple res(sequence.size());
    for (int64_t i = 0; i < SizeToLong(sequence.size()); i++) {
      if (py::isinstance<py::list>(sequence[i]) || py::isinstance<py::tuple>(sequence[i])) {
        res[i] = Unpack(sequence[i]);
      } else {
        res[i] = sequence[i];
      }
    }
    return TensorIndex(res);
  }

  static inline ShapeVector ComputeSliceShape(const ShapeVector &slice_shape, const int64_t &broadcast_shape_len,
                                              const int64_t &slice_cnt, const int64_t &fancy_position) {
    ShapeVector shape(slice_shape.size(), 1);
    shape[slice_cnt] = slice_shape[slice_cnt];
    ShapeVector temp_shape(broadcast_shape_len, 1);
    shape.insert(shape.begin() + fancy_position, temp_shape.begin(), temp_shape.end());
    return shape;
  }

  static inline py::object BroadCastTo(const ShapeVector &broadcast_shape, const py::object &item) {
    py::module np = py::module::import("numpy");
    return np.attr("broadcast_to")(item, py::cast(broadcast_shape));
  }
};

py::object GetItemIndexInfo(const tensor::Tensor &data, const py::object &index, const py::bool_ &is_ascend);

py::object SetItemIndexInfo(const tensor::Tensor &data, const py::object &index, const py::object &value,
                            const py::bool_ &is_ascend);
}  // namespace tensor
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_UTILS_TENSOR_INDEX_PY_H_
