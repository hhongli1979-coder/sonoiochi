#include "plugin/device/cpu/kernel/sparsefillemptyrows_cpu_kernel.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include "plugin/device/cpu/hal/device/cpu_device_address.h"
using namespace std;


namespace mindspore {
namespace kernel {
namespace {
constexpr size_t kSparseFillEmptyRowsInputsNum = 4;
constexpr size_t kSparseFillEmptyRowsOutputsNum = 4;
constexpr size_t kIndicesSizeNum = 2;
constexpr size_t kValuesSizeNum = 1;
constexpr size_t kDenseSizeNum = 1;

const uint32_t kInput_indices = 0;
const uint32_t kInput_values = 1;
const uint32_t kInput_dense_shape = 2;
const uint32_t kInput_default_value = 3;
const uint32_t kOutput_y_indices = 0;
const uint32_t kOutput_y_values = 1;
const uint32_t kOutput_empty_row_indicator = 2;
const uint32_t kOutput_reverse_index_map = 3;

constexpr char kKernelName[] = "SparseFillEmptyRows";


#define EIGEN_SHAPE_CAST0(INPUT) static_cast<Eigen::DenseIndex>(AnfAlgo::GetInputDeviceShape(node_ptr, INPUT)[0])
#define EIGEN_SHAPE_CAST1(INPUT) static_cast<Eigen::DenseIndex>(AnfAlgo::GetInputDeviceShape(node_ptr, INPUT)[1])

#define SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(DTYPE, TYPE) \
  case (DTYPE): {                                       \
    ret = LaunchKernel<TYPE>(inputs, outputs);          \
    break;                                              \
  }

// bool isMatrix(const std::shared_ptr<aicpu::TensorShape> shape) {
//   return shape->GetDims() == 2;
// }
// bool isVector(const std::shared_ptr<aicpu::TensorShape> shape) {
//   return shape->GetDims() == 1;
// }
// bool isScalar(const std::shared_ptr<aicpu::TensorShape> shape) {
  // return shape->GetDims() == 0;
// }
}  // namespace

void SparseFillEmptyRowsCpuKernelMod::InitKernel(const CNodePtr &kernel_node){
  node_ptr = kernel_node;
  MS_EXCEPTION_IF_NULL(kernel_node);
  output_indices_type_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  output_values_type_ = AnfAlgo::GetOutputDeviceDataType(kernel_node, 1);
  output_empty_row_indicator_type_=kNumberTypeBool;
  output_reverse_index_type_=AnfAlgo::GetOutputDeviceDataType(kernel_node, 0);
  kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
  size_t input_num = common::AnfAlgo::GetInputTensorNum(kernel_node);
  CHECK_KERNEL_INPUTS_NUM(input_num, kSparseFillEmptyRowsInputsNum, kKernelName);
  size_t output_num = common::AnfAlgo::GetOutputTensorNum(kernel_node);
  CHECK_KERNEL_OUTPUTS_NUM(output_num, kSparseFillEmptyRowsInputsNum, kKernelName);
  const auto indices_shape = AnfAlgo::GetInputDeviceShape(node_ptr, 0);
  const auto values_shape = AnfAlgo::GetInputDeviceShape(node_ptr, 1);
  const auto dense_shape = AnfAlgo::GetInputDeviceShape(node_ptr, 2);
  //indices_shape_ = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  if (indices_shape.size() != kIndicesSizeNum && indices_shape[0] !=values_shape[0] ) {
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'indices' must be a 2-D Tensor and the first dimension length "
                         "must be equal to the first dimension length of 'values' "
                      << Vector2Str(indices_shape);
  }
  if (values_shape.size() != kValuesSizeNum){
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'values' must be a 1-D Tensor "
                      << Vector2Str(values_shape);
  }
  if (dense_shape.size() != kValuesSizeNum){
    MS_LOG(EXCEPTION) << "For '" << kernel_name_
                      << "', it requires 'dense' must be a 1-D Tensor "
                      << Vector2Str(dense_shape);
  }

  // auto kernel_attr = GetKernelAttrFromNode(kernel_node);
  // auto [is_match, index] = MatchKernelAttr(kernel_attr, GetOpSupport());
  // if (!is_match) {
  //   MS_LOG(EXCEPTION) << "SparseFillEmptyRows does not support this kernel data type: " << kernel_attr;
  // }
  // kernel_func_ = func_list_[index].second;

}

template <typename T>
bool SparseFillEmptyRowsCpuKernelMod::LaunchKernel(const std::vector<kernel::AddressPtr> &inputs,
                                                   const std::vector<kernel::AddressPtr> &outputs){
  CHECK_KERNEL_INPUTS_NUM(inputs.size(), kSparseFillEmptyRowsInputsNum, kernel_name_);
  CHECK_KERNEL_OUTPUTS_NUM(outputs.size(), kSparseFillEmptyRowsOutputsNum, kernel_name_);
  // const auto *default_value = reinterpret_cast<T *>(inputs[3]->addr);
  // const auto *indices=reinterpret_cast<size_t *>(inputs[0]->addr);
  // const auto *values=reinterpret_cast<T *>(inputs[1]->addr);
  // const auto *dense_shape=reinterpret_cast<size_t *>(inputs[2]->addr);

  // auto empty_row_indicator = empty_row_indicator_e.vec<bool>();
  // auto reverse_index_map = reverse_index_map_e.vec<int64_t>();
  // auto y_indices = y_indices_e.matrix<int64_t>();
  // auto y_values = y_values_e.vec<T>();

  auto indices_ptr = reinterpret_cast<int64_t *>(inputs[0]->addr);
  // const auto indices_shape = AnfAlgo::GetInputDeviceShape(node_ptr, 0);
  Eigen::DSizes<Eigen::DenseIndex, kIndex2> indices_size(EIGEN_SHAPE_CAST0(kInput_indices),EIGEN_SHAPE_CAST1(kInput_indices));
  Eigen::TensorMap<Eigen::Tensor<int64_t, kIndex2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_indices(indices_ptr, indices_size);

  auto values_ptr = reinterpret_cast<T *>(inputs[1]->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> values_size(EIGEN_SHAPE_CAST0(kInput_values));
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_values(values_ptr,values_size);

  auto dense_shape_ptr = reinterpret_cast<int64_t *>(inputs[2]->addr);
  Eigen::DSizes<Eigen::DenseIndex, kIndex2> dense_shape_size(EIGEN_SHAPE_CAST0(kInput_dense_shape),EIGEN_SHAPE_CAST1(kInput_dense_shape));
  Eigen::TensorMap<Eigen::Tensor<int64_t, kIndex2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_dense_shape(dense_shape_ptr, dense_shape_size);

  const auto *default_value = reinterpret_cast<T *>(inputs[3]->addr);

  // auto output_indices_ptr = reinterpret_cast<int64_t *>(outputs[kOutput_indices]->addr);

  // const int64_t N = databank.indices->GetTensorShape()->GetDimSize(0);
  // const int64_t Y_N = databank.y_values->GetTensorShape()->GetDimSize(0);
  // const int64_t dense_rows = dense_shape(0);
  // int64_t rank = databank.indices->GetTensorShape()->GetDimSize(1);

  // databank.empty_row_indicator->GetTensorShape()->SetDimSizes({dense_rows});
  // databank.reverse_index_map->GetTensorShape()->SetDimSizes({N});
  const int64_t N = AnfAlgo::GetInputDeviceShape(node_ptr, kInput_indices)[0];
  const int64_t dense_rows = a_dense_shape(0);
  int64_t rank =  AnfAlgo::GetInputDeviceShape(node_ptr, kInput_indices)[1];
  cout<<"+++++++CPU1++++++++"<<endl;
  cout<<N<<endl;
  

  // databank.empty_row_indicator->GetTensorShape()->SetDimSizes({dense_rows});
  // databank.reverse_index_map->GetTensorShape()->SetDimSizes({N});
  auto output_empty_row_indicator_ptr = reinterpret_cast<bool *>(outputs[kOutput_empty_row_indicator]->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> output_empty_row_indicator_size(static_cast<Eigen::DenseIndex>(dense_rows));
  Eigen::TensorMap<Eigen::Tensor<bool, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_output_empty_row_indicator(output_empty_row_indicator_ptr,output_empty_row_indicator_size);
  
  auto output_reverse_index_map_ptr = reinterpret_cast<int64_t *>(outputs[kOutput_reverse_index_map]->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> output_reverse_index_map_size(static_cast<Eigen::DenseIndex>(N));
  Eigen::TensorMap<Eigen::Tensor<int64_t, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_output_reverse_index_map(output_reverse_index_map_ptr,output_reverse_index_map_size);

  // if (dense_rows == 0) {
  //   KERNEL_CHECK_FALSE(N == 0, KERNEL_STATUS_PARAM_INVALID,
  //                      "Received SparseTensor with dense_shape[0] = "
  //                      "0 but indices.shape[0] = [%d]",
  //                      N)
  //   // Exit early, nothing more to do.
  //   databank.y_indices->GetTensorShape()->SetDimSizes({0, rank});
  //   databank.y_values->GetTensorShape()->SetDimSizes({0});
  //   return KERNEL_STATUS_OK;
  // }
  if(dense_rows == 0){
    if(N!=0){
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                        << "', Received SparseTensor with dense_shape[0] = 0, but indices.shape[0] =  " << N ;
      return false;
    }
    auto output_y_indices_ptr = reinterpret_cast<int64_t *>(outputs[kOutput_y_indices]->addr);
    Eigen::DSizes<Eigen::DenseIndex, kIndex2> output_y_indices_size(static_cast<Eigen::DenseIndex>(0),static_cast<Eigen::DenseIndex>(rank));
    Eigen::TensorMap<Eigen::Tensor<int64_t, kIndex2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_output_y_indices(output_y_indices_ptr,output_y_indices_size);

    auto output_y_values_ptr = reinterpret_cast<T *>(outputs[kOutput_y_values]->addr);
    Eigen::DSizes<Eigen::DenseIndex, 1> output_y_values_size(static_cast<Eigen::DenseIndex>(0));
    Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_y_values(output_y_values_ptr,output_y_values_size);
    return true;
  }

  std::vector<int64_t> scratch(dense_rows, 0);
  std::vector<int64_t> filled_count(dense_rows, 0);
  // for (int64_t i = 0; i < N; ++i) {
  //   const int64_t row = indices(i, 0);
  //   KERNEL_CHECK_FALSE(
  //       row >= 0 && row < dense_rows, KERNEL_STATUS_PARAM_INVALID,
  //       "indices([%d], 0) is invalid: [%d] >= [%d]", i, row, dense_rows)
  //   ++scratch[indices(i, 0)];
  // }
  for (int64_t i = 0; i < N; ++i){
    const int64_t row = a_indices(i, 0);
    if(row < 0||row >= dense_rows){
      MS_LOG(EXCEPTION) << "For '" << kernel_name_
                         << "', indices([" << i << "], 0) is invalid: [" << row << "] >= [ " << dense_rows << "]";
      return false;
    }
    ++scratch[a_indices(i, 0)];
  }
  for (int64_t row = 0; row < dense_rows; ++row) {
    // Scratch here describes the number of elements in this dense row
    a_output_empty_row_indicator(row) = (scratch[row] == 0);
    // In filled version, each row has at least one element.
    scratch[row] = std::max(scratch[row], int64_t{1});
    if (row > 0) {
      scratch[row] += scratch[row - 1];
    }
  }
  // scratch[dense_rows - 1]
  // for (int64_t i = 0; i < scratch[dense_rows - 1]; ++i) {
  //   y_values(i) = (*default_value);
  // }
  cout<<"+++++++CPU2++++++++"<<endl;
  cout<<scratch[dense_rows - 1]<<endl;

  ShapeVector out_indcie_shape;
  out_indcie_shape.push_back(scratch[dense_rows - 1]);
  out_indcie_shape.push_back(rank);
  ShapeVector out_values_shape;
  out_values_shape.push_back(scratch[dense_rows - 1]);
  ShapeVector out_empty_row_indicator_shape;
  ShapeVector out_reverse_index_shape;
  out_empty_row_indicator_shape.push_back(dense_rows);
  out_reverse_index_shape.push_back(N);

  
  auto output_y_indices_ptr = reinterpret_cast<int64_t *>(outputs[kOutput_y_indices]->addr);
  Eigen::DSizes<Eigen::DenseIndex, kIndex2> output_y_indices_size(static_cast<Eigen::DenseIndex>(scratch[dense_rows - 1]),static_cast<Eigen::DenseIndex>(rank));
  Eigen::TensorMap<Eigen::Tensor<int64_t, kIndex2, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_output_y_indices(output_y_indices_ptr,output_y_indices_size);

  auto output_y_values_ptr = reinterpret_cast<T *>(outputs[kOutput_y_values]->addr);
  Eigen::DSizes<Eigen::DenseIndex, 1> output_y_values_size(static_cast<Eigen::DenseIndex>(scratch[dense_rows - 1]));
  Eigen::TensorMap<Eigen::Tensor<T, 1, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned> a_y_values(output_y_values_ptr,output_y_values_size);

  // scratch[dense_rows - 1]
  for (int64_t i = 0; i < scratch[dense_rows - 1]; ++i) {
    a_y_values(i) = (*default_value);
  }

  // for (int64_t i = 0; i < N; ++i) {
  //   const int64_t row = indices(i, 0);
  //   int64_t &offset = filled_count[row];
  //   const int64_t output_i = ((row == 0) ? 0 : scratch[row - 1]) + offset;
  //   offset++;  // Increment the filled count for this row.
  //   std::copy_n(&indices(i, 0), rank, &y_indices(output_i, 0));
  //   y_values(output_i) = values(i);
  //   // We'll need this reverse index map to backprop correctly.
  //   reverse_index_map(i) = output_i;
  // }
  for (int64_t i = 0; i < N; ++i){
    const int64_t row = a_indices(i, 0);
    int64_t &offset = filled_count[row];
    const int64_t output_i = ((row == 0) ? 0 : scratch[row - 1]) + offset;
    offset++;  // Increment the filled count for this row.
    std::copy_n(&a_indices(i, 0), rank, &a_output_y_indices(output_i, 0));
    a_y_values(output_i) = a_values(i);
    // We'll need this reverse index map to backprop correctly.
    a_output_reverse_index_map(i) = output_i;

  }

  // // Fill in values for rows that are missing
  // for (int64_t row = 0; row < dense_rows; ++row) {
  //   const int64_t row_count = filled_count[row];
  //   if (row_count == 0) {  // We haven't filled this row
  //     const int64_t starting_index = (row == 0) ? 0 : scratch[row - 1];
  //     // Remaining index values were set to zero already.
  //     // The value at this index was set to default_value already.
  //     // Just need to set the row index in the right location.
  //     y_indices(starting_index, 0) = row;
  //   }
  // }
  for (int64_t row = 0; row < dense_rows; ++row){
    const int64_t row_count = filled_count[row];
    if (row_count == 0) {  // We haven't filled this row
      const int64_t starting_index = (row == 0) ? 0 : scratch[row - 1];
      // Remaining index values were set to zero already.
      // The value at this index was set to default_value already.
      // Just need to set the row index in the right location.
      a_output_y_indices(starting_index, 0) = row;
    }
  }
  common::AnfAlgo::SetOutputInferTypeAndShape({output_indices_type_,output_values_type_,output_empty_row_indicator_type_,output_reverse_index_type_}, {out_indcie_shape,out_values_shape,out_empty_row_indicator_shape,out_reverse_index_shape}, cnode_ptr_.lock().get());

  return true;

}

std::vector<KernelAttr> SparseFillEmptyRowsCpuKernelMod::GetOpSupport() {
  static std::vector<KernelAttr> support_list = {KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt8)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt8)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt8)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeUInt8)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeUInt8)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeUInt8)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt16)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt16)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt16)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeUInt16)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeUInt16)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeUInt16)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt32)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt32)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt32)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kObjectTypeString)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kObjectTypeString)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kObjectTypeString)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeFloat16)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeFloat16)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeFloat16)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeFloat)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeFloat)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeFloat)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeBool)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeFloat64)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeFloat64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeFloat64)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeComplex64)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeComplex64)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeComplex64)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64),
                                                 KernelAttr()
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeComplex128)
                                                   .AddInputAttr(kNumberTypeInt64)
                                                   .AddInputAttr(kNumberTypeComplex128)
                                                   .AddOutputAttr(kNumberTypeInt64)
                                                   .AddOutputAttr(kNumberTypeComplex128)
                                                   .AddOutputAttr(kNumberTypeBool)
                                                   .AddOutputAttr(kNumberTypeInt64)};
  return support_list;
}

bool SparseFillEmptyRowsCpuKernelMod::Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs){
  bool ret = false;
  auto data_type = AnfAlgo::GetInputDeviceDataType(node_ptr, kInput_values);
  switch (data_type){
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeInt8, int8_t)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeUInt8, uint8_t)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeInt16, int16_t)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeUInt16, uint16_t)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeInt32, int32_t)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeInt64, int64_t)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kObjectTypeString, string)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeFloat16, Eigen::half)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeFloat, float)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeBool, bool)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeFloat64, double)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeComplex64, std::complex<float>)
    SPARSE_FILL_EMPTY_ROWS_COMPUTE_CASE(kNumberTypeComplex128, std::complex<double>)
    default:
      MS_LOG(EXCEPTION) << "For '" << kernel_name_ << "', Unsupported input data type: " << data_type << ".";
  }
  return ret;
}


MS_KERNEL_FACTORY_REG(NativeCpuKernelMod, SparseFillEmptyRows, SparseFillEmptyRowsCpuKernelMod);

}
}