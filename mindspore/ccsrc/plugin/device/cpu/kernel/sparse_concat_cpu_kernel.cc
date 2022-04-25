/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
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

#include "plugin/device/cpu/kernel/sparse_concat_cpu_kernel.h"

#include <iostream>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <algorithm>
#include <numeric>
#include "utils/ms_utils.h"
#include "plugin/device/cpu/hal/device/cpu_device_address.h"

namespace mindspore {
namespace kernel {
namespace {
class DimComparator {
 public:
  DimComparator(
    const Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> &ix,
    const std::vector<int64_t> &order, const std::vector<int64_t> &shape)
      : ix_(ix), order_(order), dims_(shape.size()) {}

  inline bool operator()(const int64_t i, const int64_t j) const {
    for (int di = 0; di < dims_; ++di) {
      const int64_t d = order_[di];
      if (ix_(i, d) < ix_(j, d)) {
        return true;
      }
      if (ix_(i, d) > ix_(j, d)) {
        return false;
      }
    }
    return false;
  }

  // Compares two indices taken from corresponding index matrices, using the
  // standard, row-major (or lexicographic) order.  Useful for cases that need
  // to distinguish between all three orderings (<, ==, >).
  inline static int cmp(
    const Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> &a_idx,
    const Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> &b_idx,
    const int64_t a_row, const int64_t b_row, const int dims) {
    for (int d = 0; d < dims; ++d) {
      const int64_t a = a_idx(a_row, d);
      const int64_t b = b_idx(b_row, d);
      if (a < b) {
        return -1;
      } else if (a > b) {
        return 1;
      }
    }
    return 0;
  }

 protected:
  const Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> ix_;
  const std::vector<int64_t> order_;
  const int dims_;
};
template <int ORDER_DIM>
class FixedDimComparator : DimComparator {
 public:
  FixedDimComparator(
    const Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> &ix,
    const std::vector<int64_t> &order, const std::vector<int64_t> &shape)
      : DimComparator(ix, order, shape) {}
  inline bool operator()(const int64_t i, const int64_t j) const {
    bool value = false;
    for (int di = 0; di < ORDER_DIM; ++di) {
      const int64_t d = order_[di];
      if (ix_(i, d) < ix_(j, d)) {
        value = true;
        break;
      }
      if (ix_(i, d) > ix_(j, d)) break;
    }
    return value;
  }
};
template <class T>
class MySparseTensor {
 public:
  MySparseTensor() : dims_(0) {}
  ~MySparseTensor() = default;
  void CreateSparseTensor(
    Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> ix,
    Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> vals,
    std::vector<int64_t> shape, std::vector<int64_t> order) {
    int64_t dims = shape.size();
    ix_ =
      std::make_shared<Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>>(
        ix);
    vals_ =
      std::make_shared<Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>>(vals);
    shape_.assign(shape.begin(), shape.end());
    order_.assign(order.begin(), order.end());
    dims_ = dims;
  }
  void Reorder(const std::vector<int64_t> &order) {
    MS_EXCEPTION_IF_CHECK_FAIL(order.size() == (std::size_t)dims_, "Order length must be SparseTensor rank");
    auto ix_t = *ix_;
    auto vals_t = *vals_;

    std::vector<int64_t> reorder(ix_t.dimension(0));
    std::iota(reorder.begin(), reorder.end(), 0);

    // Sort to get order of indices
    switch (order.size()) {
#define CASE_SORT(ORDER_SIZE)                                   \
  case ORDER_SIZE: {                                            \
    FixedDimComparator<ORDER_SIZE> sorter(ix_t, order, shape_); \
    std::sort(reorder.begin(), reorder.end(), sorter);          \
    break;                                                      \
  }
      CASE_SORT(0);
      CASE_SORT(1);
      CASE_SORT(2);
      CASE_SORT(3);
      CASE_SORT(4);
      CASE_SORT(5);
#undef CASE_SORT
      default: {
        DimComparator sorter(ix_t, order, shape_);
        std::sort(reorder.begin(), reorder.end(), sorter);
      }
    }

    // We have a forward reordering, but what we'll need is a
    // permutation (the inverse).  This can be calculated with O(1)
    // additional
    // and O(n) time (INVPERM) but we just do the simple thing here.
    std::vector<size_t> permutation(reorder.size());
    for (std::size_t n = 0; n < reorder.size(); ++n) {
      permutation[reorder[n]] = n;
    }

    // Update indices & values by converting the permutations to
    // a product of transpositions.  Iterate over the cycles in the
    // permutation, and convert each of those into a product of
    // transpositions (swaps):
    //   https://en.wikipedia.org/wiki/Cyclic_permutation
    // This is N swaps, 2*N comparisons.
    for (std::size_t n = 0; n + 1 < permutation.size(); ++n) {
      while (n != permutation[n]) {
        std::size_t r = permutation[n];
        std::swap_ranges(&(ix_t(n, 0)), &(ix_t(n + 1, 0)), &(ix_t(r, 0)));
        std::swap(vals_t(n), vals_t(r));
        std::swap(permutation[n], permutation[r]);
      }
    }

    order_.assign(order.begin(), order.end());
  }
  static MySparseTensor<T> *Concat(
    const std::vector<MySparseTensor<T> *> &tensors,
    Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> &output_ix,
    Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> &output_vals) {
    const int dims = tensors[0]->dims_;
    auto order_0 = tensors[0]->order_;
    const int primary_dim = order_0[0];
    std::vector<int64_t> final_order(order_0.begin(), order_0.end());
    std::vector<int64_t> final_shape(tensors[0]->shape_.begin(), tensors[0]->shape_.end());
    final_shape[primary_dim] = 0;  // We'll build this up as we go along.
    int num_entries = 0;

    bool fully_ordered = true;
    for (const MySparseTensor<T> *st : tensors) {
      if (st->order_ != final_order) fully_ordered = false;
      const std::vector<int64_t> &st_shape = st->shape_;

      // Update dimension of final shape
      final_shape[primary_dim] = (final_shape[primary_dim] + st_shape[primary_dim]);

      num_entries += st->ix_->dimension(0);  // Update number of entries
    }

    // If nonconsistent ordering among inputs, set final order to -1s.
    if (!fully_ordered) {
      final_order = std::vector<int64_t>(final_shape.size(), -1);
    }

    Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> ix_t = output_ix;
    Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> vals_t = output_vals;

    Eigen::DenseIndex offset = 0;
    int64_t shape_offset = 0;
    for (const MySparseTensor<T> *st : tensors) {
      const int st_num_entries = st->ix_->dimension(0);

      // Fill in indices & values.
      std::copy_n(&((*(st->vals_))(0)), st_num_entries, &vals_t(offset));

      const auto *st_ix = &((*(st->ix_))(0, 0));
      auto *ix_out = &ix_t(offset, 0);
      for (int i = 0; i < st_num_entries * dims; ++i) {
        *ix_out++ = *st_ix++ + ((i % dims == primary_dim) ? shape_offset : 0);
      }

      offset += st_num_entries;
      shape_offset += st->shape_[primary_dim];
    }
    MySparseTensor<T> *res = new MySparseTensor<T>();
    res->CreateSparseTensor(output_ix, output_vals, final_shape, final_order);
    return res;
  }
  std::vector<int64_t> shape() { return shape_; };

 private:
  std::shared_ptr<Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>> ix_;
  std::shared_ptr<Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>> vals_;
  std::vector<int64_t> shape_;
  std::vector<int64_t> order_;
  int32_t dims_;
};
}  // namespace

template <typename T>
bool SparseConcatCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,

                                            const std::vector<kernel::AddressPtr> &outputs) {
  int64_t concat_dim_attr_ = common::AnfAlgo::GetNodeAttr<int64_t>(node_wpt_, "concat_dim");
  int64_t N = common::AnfAlgo::GetNodeAttr<int64_t>(node_wpt_, "N");
  std::vector<Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>> inds_t;
  std::vector<Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>> vals_t;
  std::vector<Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>> shapes_t;
  for (int i = 0; i < N; i++) {
    kernel::AddressPtr indice = inputs[i];
    kernel::AddressPtr value = inputs[i + N];
    kernel::AddressPtr shape = inputs[i + N * 2];

    auto indice_shape = AnfAlgo::GetInputDeviceShape(node_wpt_, i);
    MS_EXCEPTION_IF_CHECK_FAIL(indice_shape.size() == 2,
                               "Input indices should be a Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, "
                               "Eigen::DenseIndex>, Eigen::Aligned>");

    auto value_shape = AnfAlgo::GetInputDeviceShape(node_wpt_, i + N);
    MS_EXCEPTION_IF_CHECK_FAIL(value_shape.size() == 1, "Input values should be a vector");

    auto shape_shape = AnfAlgo::GetInputDeviceShape(node_wpt_, i + 2 * N);
    MS_EXCEPTION_IF_CHECK_FAIL(shape_shape.size() == 1, "Input shapes should be a vector");

    int64_t ind_dim0 = indice_shape[0];
    int64_t ind_dim1 = indice_shape[1];
    int64_t val_dim0 = value_shape[0];
    int64_t shape_dim0 = shape_shape[0];
    MS_EXCEPTION_IF_CHECK_FAIL(ind_dim0 == val_dim0, "indices dim_size_0  != values dim_size_0");
    MS_EXCEPTION_IF_CHECK_FAIL(ind_dim1 == shape_dim0, "indices dim_size_1  != shapes dim_size_0");

    Eigen::DSizes<Eigen::DenseIndex, 2> indice_dsize(indice_shape[0], indice_shape[1]);
    Eigen::DSizes<Eigen::DenseIndex, 1> value_dsize(value_shape[0]);
    Eigen::DSizes<Eigen::DenseIndex, 1> shape_dsize(shape_shape[0]);
    auto indice_ptr = reinterpret_cast<int64_t *>(inputs[i]->addr);
    auto value_ptr = reinterpret_cast<T *>(inputs[i + N]->addr);
    auto shape_ptr = reinterpret_cast<int64_t *>(inputs[i + 2 * N]->addr);

    Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> indiceET(
      indice_ptr, indice_dsize);
    Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> valueET(value_ptr,
                                                                                                      value_dsize);
    Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> shapeET(
      shape_ptr, shape_dsize);
    inds_t.push_back(indiceET);
    vals_t.push_back(valueET);
    shapes_t.push_back(shapeET);
  }
  const Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> input_shape =
    shapes_t[0];
  const int input_rank = input_shape.size();
  const int concat_dim = (concat_dim_attr_ < 0) ? input_rank + concat_dim_attr_ : concat_dim_attr_;
  MS_EXCEPTION_IF_CHECK_FAIL(concat_dim >= 0 && concat_dim < input_rank, "concat_dim error");

  for (int i = 1; i < N; i++) {
    Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> current_shape =
      shapes_t[i];
    MS_EXCEPTION_IF_CHECK_FAIL(current_shape.size() == input_rank, "Ranks of all input tensors must match");
    for (int j = 0; j < input_rank; j++) {
      if (j != concat_dim) {
        MS_EXCEPTION_IF_CHECK_FAIL(input_shape(j) == current_shape(j), "Input shapes must match except concat_dim");
      }
    }
  }
  std::vector<int64_t> std_order(input_rank);
  std::iota(std_order.begin(), std_order.end(), 0);

  std::vector<int64_t> concat_order;
  concat_order.reserve(input_rank);
  concat_order.push_back(concat_dim);
  for (int j = 0; j < input_rank; ++j) {
    if (j != concat_dim) {
      concat_order.push_back(j);
    }
  }
  std::vector<MySparseTensor<T> *> sp_inputs;
  for (int i = 0; i < N; ++i) {
    std::vector<int64_t> current_shape;
    for (int j = 0; j < input_rank; j++) current_shape.push_back(shapes_t[i](j));
    MySparseTensor<T> *tensor = new MySparseTensor<T>();
    tensor->CreateSparseTensor(inds_t[i], vals_t[i], current_shape, std_order);
    sp_inputs.push_back(std::move(tensor));
    sp_inputs[i]->Reorder(concat_order);
  }
  auto out_indices_shape = AnfAlgo::GetOutputDeviceShape(node_wpt_, 0);
  auto out_values_shape = AnfAlgo::GetOutputDeviceShape(node_wpt_, 1);
  auto out_shape_shape = AnfAlgo::GetOutputDeviceShape(node_wpt_, 2);
  Eigen::DSizes<Eigen::DenseIndex, 2> out_indices_dsize(out_indices_shape[0], out_indices_shape[1]);
  Eigen::DSizes<Eigen::DenseIndex, 1> out_values_dsize(out_values_shape[0]);
  Eigen::DSizes<Eigen::DenseIndex, 1> out_shape_dsize(out_shape_shape[0]);
  auto out_indices_ptr = reinterpret_cast<int64_t *>(outputs[0]->addr);
  auto out_values_ptr = reinterpret_cast<T *>(outputs[1]->addr);
  auto out_shape_ptr = reinterpret_cast<int64_t *>(outputs[2]->addr);
  Eigen::TensorMap<Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> output_ix(
    out_indices_ptr, out_indices_dsize);
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> output_vals(
    out_values_ptr, out_values_dsize);
  Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> output_shape(
    out_shape_ptr, out_shape_dsize);
  MySparseTensor<T> *concat = MySparseTensor<T>::Concat(sp_inputs, output_ix, output_vals);
  concat->Reorder(std_order);

  auto concat_shape = concat->shape();
  for (std::size_t i = 0; i < concat_shape.size(); i++) {
    output_shape(i) = concat_shape[i];
  }
  return true;
}

bool SparseConcatCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                                      const std::vector<AddressPtr> &outputs) {
  int64_t N = common::AnfAlgo::GetNodeAttr<int64_t>(node_wpt_, "N");
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), size_t(3 * N), kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), size_t(3), kernel_name_);
  auto data_type = AnfAlgo::GetInputDeviceDataType(node_wpt_, N);
  switch (data_type) {
    case kNumberTypeInt8:
      return LaunchKernel<int8_t>(inputs, outputs);
    case kNumberTypeUInt8:
      return LaunchKernel<uint8_t>(inputs, outputs);
    case kNumberTypeInt16:
      return LaunchKernel<int16_t>(inputs, outputs);
    case kNumberTypeUInt16:
      return LaunchKernel<uint16_t>(inputs, outputs);
    case kNumberTypeInt32:
      return LaunchKernel<int32_t>(inputs, outputs);
    case kNumberTypeUInt32:
      return LaunchKernel<uint32_t>(inputs, outputs);
    case kNumberTypeInt64:
      return LaunchKernel<int64_t>(inputs, outputs);
    case kNumberTypeUInt64:
      return LaunchKernel<uint64_t>(inputs, outputs);
    case kNumberTypeFloat16:
      return LaunchKernel<Eigen::half>(inputs, outputs);
    case kNumberTypeFloat32:
      return LaunchKernel<float>(inputs, outputs);
    case kNumberTypeBool:
      return LaunchKernel<bool>(inputs, outputs);
    case kNumberTypeFloat64:
      return LaunchKernel<double>(inputs, outputs);
    case kNumberTypeComplex64:
      return LaunchKernel<std::complex<float>>(inputs, outputs);
    case kNumberTypeComplex128:
      return LaunchKernel<std::complex<double>>(inputs, outputs);
    default:
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', the dtype of input " << TypeIdToType(data_type)->ToString()
                        << " not support.";
      return false;
  }
}
void SparseConcatCpuKernelMod::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  node_wpt_ = kernel_node;
}

MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseConcat, SparseConcatCpuKernelMod);

}  // namespace kernel
}  // namespace mindspore
