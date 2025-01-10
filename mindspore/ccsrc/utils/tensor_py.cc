/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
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

#include "include/common/utils/tensor_py.h"

#include "utils/log_adapter.h"

namespace mindspore {
namespace tensor {
TensorPython::TensorPython(const TensorPtr &input) { tensor_ = input; }

TensorPython::TensorPython(int64_t input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(int32_t input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(int16_t input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(int8_t input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(const std::vector<int64_t> &input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(const std::vector<int32_t> &input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(const std::vector<double> &input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(const std::vector<float> &input, const TypePtr &data_type) {
  tensor_ = std::make_shared<Tensor>(input, data_type);
}

TensorPython::TensorPython(const TensorPython &input)
    : init_finished_flag_(input.init_finished_flag_),
      const_arg_flag_(input.const_arg_flag_),
      virtual_flag_(input.virtual_flag_),
      ms_parameter_output_(input.ms_parameter_output_),
      initializer_(input.initializer_),
      parent_tensor_(input.parent_tensor_),
      index_of_parent_(input.index_of_parent_),
      symbolic_shape_(input.symbolic_shape_),
      device_(input.device_),
      tensor_(input.tensor_),
      flatten_tensor_(input.flatten_tensor_) {}

TensorPython::TensorPython(TypeId data_type, const ShapeVector &shape) {
  tensor_ = std::make_shared<Tensor>(data_type, shape);
}

bool TensorPython::IsInitFinished() { return init_finished_flag_; }

void TensorPython::SetInitFinished(bool flag) { init_finished_flag_ = flag; }

bool TensorPython::IsConstArg() { return const_arg_flag_; }

void TensorPython::SetConstArg(bool flag) { const_arg_flag_ = flag; }

bool TensorPython::IsVirtual() { return virtual_flag_; }

void TensorPython::SetVirtualFlag(bool flag) { virtual_flag_ = flag; }

const py::object TensorPython::GetInitializer() const {
  if (!initializer_.check() || initializer_.is_none()) {
    return py::none();
  }
  return initializer_;
}

void TensorPython::SetInitializer(const py::object &init) { initializer_ = init; }

const std::string TensorPython::GetDevice() const { return device_; }

void TensorPython::SetDevice(const std::string &dev) { device_ = dev; }

const TensorPtr TensorPython::GetTensor() const {
  MS_EXCEPTION_IF_NULL(tensor_);
  TensorPtr tensor = std::dynamic_pointer_cast<Tensor>(tensor_);
  MS_EXCEPTION_IF_NULL(tensor);
  return tensor;
}

const BaseTensorPtr TensorPython::GetBaseTensor() const {
  MS_EXCEPTION_IF_NULL(tensor_);
  return tensor_;
}

const py::object TensorPython::GetParentTensor() {
  if (!parent_tensor_.check() || parent_tensor_.is_none()) {
    return py::none();
  }
  return parent_tensor_;
}

void TensorPython::SetParentTensor(const py::object &parent) { parent_tensor_ = parent; }

const py::object TensorPython::GetIndexOfParent() {
  if (!index_of_parent_.check() || index_of_parent_.is_none()) {
    return py::none();
  }
  return index_of_parent_;
}

void TensorPython::SetIndexOfParent(const py::object &index) { index_of_parent_ = index; }

const py::object TensorPython::GetSymbolicShape() const {
  if (!symbolic_shape_.check() || symbolic_shape_.is_none()) {
    return py::none();
  }
  return symbolic_shape_;
}

void TensorPython::SetSymbolicShape(const py::object &symbolic) { symbolic_shape_ = symbolic; }

py::tuple TensorPython::GetPyTupleShape() {
  auto &shape = GetTensor()->shape();
  py::tuple dims(shape.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = py::int_(shape[i]);
  }
  return dims;
}

py::int_ TensorPython::GetPyItemSize() { return GetTensor()->data().itemsize(); }

py::int_ TensorPython::GetPyNBytes() { return GetTensor()->data().nbytes(); }

static std::vector<ssize_t> GetStrides(const std::vector<ssize_t> &shape, ssize_t item_size) {
  std::vector<ssize_t> strides;
  strides.reserve(shape.size());
  const auto ndim = shape.size();
  for (size_t i = 0; i < ndim; ++i) {
    auto stride = item_size;
    for (size_t j = i + 1; j < ndim; ++j) {
      stride *= shape[j];
    }
    strides.push_back(stride);
  }
  return strides;
}

py::tuple TensorPython::GetPyTupleStrides() {
  auto tensor = GetTensor();
  std::vector<ssize_t> shape(tensor->shape().begin(), tensor->shape().end());
  std::vector<ssize_t> strides = GetStrides(shape, tensor->data().itemsize());
  py::tuple py_strides(strides.size());
  for (size_t i = 0; i < strides.size(); ++i) {
    py_strides[i] = py::int_(strides[i]);
  }
  return py_strides;
}

TypePtr TensorPython::GetDtype() const { return GetTensor()->Dtype(); }

TypePtr TensorPython::SetDtype(const TypePtr type) { return GetTensor()->SetDtype(type); }

TypeId TensorPython::GetDataType() const { return GetTensor()->data_type(); }

const ShapeVector &TensorPython::GetShape() const { return GetTensor()->shape(); }

bool TensorPython::IsInit() const { return GetTensor()->is_init(); }

void TensorPython::SetInitFlag(bool flag) { GetTensor()->set_init_flag(flag); }

bool TensorPython::IsAdapter() const { return GetTensor()->is_adapter(); }

void TensorPython::SetAdapterFlag(bool flag) { GetTensor()->set_adapter_flag(flag); }

void TensorPython::SetShape(const ShapeVector &shape) { GetTensor()->set_shape(shape); }

bool TensorPython::IsPersistentData() const { return GetTensor()->is_persistent_data(); }

int TensorPython::DataDim() const { return GetTensor()->DataDim(); }

TensorPython &TensorPython::AssignValue(const Tensor &tensor) {
  GetTensor()->AssignValue(tensor);
  return *this;
}

TensorPython &TensorPython::AssignValue(const TensorPython &tensorpy) {
  auto tensor = tensorpy.GetTensor().get();
  GetTensor()->AssignValue(*tensor);
  return *this;
}

bool TensorPython::Offload(const std::string &file_path) { return GetTensor()->Offload(file_path); }

const std::string TensorPython::GetOffloadFilePath() const { return GetTensor()->GetOffloadFilePath(); }

void TensorPython::SetCastDtype(const TypePtr &dtype) { GetTensor()->set_cast_dtype(dtype); }

void TensorPython::DataSync(bool need_wait) const { GetTensor()->data_sync(need_wait); }

void TensorPython::ExecuteLazyTask() const { GetTensor()->ExecuteLazyTask(); }

bool TensorPython::IsContiguous() const { return GetTensor()->is_contiguous(); }

std::vector<int64_t> TensorPython::GetStride() const { return GetTensor()->stride(); }

const int64_t TensorPython::GetStorageOffset() const { return GetTensor()->storage_offset(); }

std::string TensorPython::ToString() const { return GetTensor()->ToString(); }

std::string TensorPython::ToStringRepr() const { return GetTensor()->ToStringRepr(); }

bool TensorPython::CheckStub() { return Tensor::CheckStub(); }

ParamInfoPtr TensorPython::GetParamInfo() const { return GetTensor()->param_info(); }

void TensorPython::SetParamInfo(const ParamInfoPtr &param_info) {
  MS_EXCEPTION_IF_NULL(tensor_);
  GetTensor()->set_param_info(param_info);
}

const TensorPyPtr TensorPython::GetFlattenTensor() { return flatten_tensor_; }

void TensorPython::SetFlattenTensor(const TensorPyPtr tensor) {
  if (tensor == nullptr) {
    return;
  }
  flatten_tensor_ = tensor;
}

bool TensorPython::IsFlattened(const TensorPyPtrList &tensorpys) {
  TensorPtrList tensors;
  (void)std::transform(tensorpys.begin(), tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPyPtr &p) { return p->GetTensor(); });
  return Tensor::IsFlattened(tensors);
}

TensorPyPtrList TensorPython::FlattenTensors(const TensorPyPtrList &tensorpys, size_t fusion_size) {
  TensorPtrList tensors;
  (void)std::transform(tensorpys.begin(), tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPyPtr &p) { return p->GetTensor(); });
  TensorPtrList out_tensors = Tensor::FlattenTensors(tensors, fusion_size);
  TensorPyPtrList out;
  (void)std::transform(out_tensors.begin(), out_tensors.end(), std::back_inserter(out),
                       [&tensorpys](const TensorPtr &p) {
                         auto tensorpy = std::make_shared<TensorPython>(p);
                         for (auto t : tensorpys) {
                           auto flatten = Tensor::GetFlattenedTensor(t->GetTensor());
                           if (p == flatten) {
                             t->SetFlattenTensor(tensorpy);
                           }
                         }
                         return tensorpy;
                       });
  return out;
}

TensorPyPtrList TensorPython::GetFlattenedTensors(const TensorPyPtrList &tensorpys) {
  TensorPtrList tensors;
  (void)std::transform(tensorpys.begin(), tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPyPtr &p) { return p->GetTensor(); });
  TensorPtrList out_tensors = Tensor::GetFlattenedTensors(tensors);
  if (out_tensors.empty()) {
    return {};
  }

  // Use std::map to keep order by type id.
  std::map<TypeId, OrderedSet<TensorPyPtr>> chunk_map;
  for (auto &tensorpy : tensorpys) {
    auto owner_tensorpy = tensorpy->GetFlattenTensor();
    auto get_normalize_type = [](TypeId id) {
      if (id == kNumberTypeFloat) {
        // kNumberTypeFloat is an alias of kNumberTypeFloat32.
        return kNumberTypeFloat32;
      }
      return id;
    };
    auto chunk_dtype = get_normalize_type(tensorpy->GetDataType());
    chunk_map[chunk_dtype].add(owner_tensorpy);
  }
  // Generate result tensorpy list.
  TensorPyPtrList result_tensorpys;
  for (auto &entry : chunk_map) {
    auto &chunk_tensors = entry.second;
    (void)result_tensorpys.insert(result_tensorpys.end(), chunk_tensors.begin(), chunk_tensors.end());
  }
  return result_tensorpys;
}

size_t TensorPython::GetFusionSize(const TensorPyPtrList &flat_tensorpys) {
  TensorPtrList tensors;
  (void)std::transform(flat_tensorpys.begin(), flat_tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPyPtr &p) { return p->GetTensor(); });
  return Tensor::GetFusionSize(tensors);
}

const size_t TensorPython::GetDataSize() const { return GetTensor()->DataSize(); }

void *TensorPython::GetTensorDataObject() const { return GetTensor()->data_c(); }

const DeviceSyncPtr TensorPython::GetDeviceAddress() const { return GetTensor()->device_address(); }

bool TensorPython::IsMSParameterOutput() const { return ms_parameter_output_; }

void TensorPython::SetMSParameterOutput(bool flag) { ms_parameter_output_ = flag; }

bool TensorPython::HasAutoGrad() const { return GetTensor()->HasAutoGrad(); }

bool TensorPython::NeedContiguous() const { return GetBaseTensor()->NeedContiguous(); }

bool IsPyObjectTensorPy(const py::handle &obj) { return py::isinstance<TensorPython>(obj); }

const TensorPyPtr ConvertPyObject2TensorPy(const py::handle &obj) { return obj.cast<TensorPyPtr>(); }

bool IsPyObjectTensor(const py::handle &obj) { return IsPyObjectTensorPy(obj) || py::isinstance<Tensor>(obj); }

const TensorPtr ConvertPyObject2Tensor(const py::handle &obj) {
  if (IsPyObjectTensorPy(obj)) {
    TensorPyPtr tensorpy = ConvertPyObject2TensorPy(obj);
    return tensorpy->GetTensor();
  }

  if (py::isinstance<Tensor>(obj)) {
    return obj.cast<TensorPtr>();
  }

  return nullptr;
}

}  // namespace tensor
}  // namespace mindspore
