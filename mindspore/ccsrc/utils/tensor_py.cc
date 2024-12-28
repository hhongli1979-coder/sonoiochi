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
TensorPython::TensorPython(const TensorPtr &input) { tensorData = input; }

TensorPython::TensorPython(int64_t input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(int32_t input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(int16_t input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(int8_t input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(const std::vector<int64_t> &input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(const std::vector<int32_t> &input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(const std::vector<double> &input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(const std::vector<float> &input, const TypePtr &dataType) {
  tensorData = std::make_shared<Tensor>(input, dataType);
}

TensorPython::TensorPython(const TensorPython &input)
    : tensorData(input.tensorData),
      init_finished_flag_(input.init_finished_flag_),
      const_arg_flag_(input.const_arg_flag_),
      virtual_flag_(input.virtual_flag_),
      initializer_(input.initializer_),
      device(input.device),
      parentTensor(input.parentTensor),
      indexOfParent(input.indexOfParent),
      symbolicShape(input.symbolicShape),
      msParameterOutput(input.msParameterOutput),
      flattenTensor(input.flattenTensor) {}

TensorPython::TensorPython(TypeId dataType, const ShapeVector &shape) {
  tensorData = std::make_shared<Tensor>(dataType, shape);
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

const py::object TensorPython::GetDevice() const {
  if (!device.check() || device.is_none()) {
    return py::none();
  }
  return device;
}

void TensorPython::SetDevice(const py::object &dev) { device = dev; }

const TensorPtr TensorPython::GetTensor() const {
  MS_EXCEPTION_IF_NULL(tensorData);
  return tensorData;
}

const py::object TensorPython::GetParentTensor() {
  if (!parentTensor.check() || parentTensor.is_none()) {
    return py::none();
  }
  return parentTensor;
}

void TensorPython::SetParentTensor(const py::object &parent) { parentTensor = parent; }

const py::object TensorPython::GetIndexOfParent() {
  if (!indexOfParent.check() || indexOfParent.is_none()) {
    return py::none();
  }
  return indexOfParent;
}

void TensorPython::SetIndexOfParent(const py::object &index) { indexOfParent = index; }

const py::object TensorPython::GetSymbolicShape() const {
  if (!symbolicShape.check() || symbolicShape.is_none()) {
    return py::none();
  }
  return symbolicShape;
}

void TensorPython::SetSymbolicShape(const py::object &symbolic) { symbolicShape = symbolic; }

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

void TensorPython::SetParamInfo(const ParamInfoPtr &paramInfo) {
  MS_EXCEPTION_IF_NULL(tensorData);
  GetTensor()->set_param_info(paramInfo);
}

const TensorPyPtr TensorPython::GetFlattenTensor() { return flattenTensor; }

void TensorPython::SetFlattenTensor(const TensorPyPtr tensor) {
  if (tensor == nullptr) {
    return;
  }
  flattenTensor = tensor;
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
  TensorPtrList outTensors = Tensor::FlattenTensors(tensors, fusion_size);
  TensorPyPtrList out;
  (void)std::transform(outTensors.begin(), outTensors.end(), std::back_inserter(out), [&tensorpys](const TensorPtr &p) {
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
  TensorPtrList outTensors = Tensor::GetFlattenedTensors(tensors);
  if (outTensors.empty()) {
    return {};
  }

  // Use std::map to keep order by type id.
  std::map<TypeId, OrderedSet<TensorPyPtr>> chunkMap;
  for (auto &tensorpy : tensorpys) {
    auto ownerTensorpy = tensorpy->GetFlattenTensor();
    auto getNormalizeType = [](TypeId id) {
      if (id == kNumberTypeFloat) {
        // kNumberTypeFloat is an alias of kNumberTypeFloat32.
        return kNumberTypeFloat32;
      }
      return id;
    };
    auto chunkDtype = getNormalizeType(tensorpy->GetDataType());
    chunkMap[chunkDtype].add(ownerTensorpy);
  }
  // Generate result tensorpy list.
  TensorPyPtrList resultTensorpys;
  for (auto &entry : chunkMap) {
    auto &chunkTensors = entry.second;
    (void)resultTensorpys.insert(resultTensorpys.end(), chunkTensors.begin(), chunkTensors.end());
  }
  return resultTensorpys;
}

size_t TensorPython::GetFusionSize(const TensorPyPtrList &flatTensorpys) {
  TensorPtrList tensors;
  (void)std::transform(flatTensorpys.begin(), flatTensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPyPtr &p) { return p->GetTensor(); });
  return Tensor::GetFusionSize(tensors);
}

const size_t TensorPython::GetDataSize() const { return GetTensor()->DataSize(); }

void *TensorPython::GetTensorDataObject() const { return GetTensor()->data_c(); }

const DeviceSyncPtr TensorPython::GetDeviceAddress() const { return GetTensor()->device_address(); }

bool TensorPython::IsMSParameterOutput() const { return msParameterOutput; }

void TensorPython::SetMSParameterOutput(bool flag) { msParameterOutput = flag; }

bool TensorPython::HasAutoGrad() const { return GetTensor()->HasAutoGrad(); }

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
