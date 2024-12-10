/**
 * Copyright 2020-2024 Huawei Technologies Co., Ltd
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

#include "pybind_api/ir/tensor_py.h"

#include <utility>
#include <algorithm>
#include <map>

#include "include/common/pybind_api/api_register.h"
#include "abstract/abstract_value.h"
#include "utils/cache_embedding_hashmap_struct.h"
#include "include/common/utils/python_adapter.h"
#include "mindspore/ccsrc/include/backend/distributed/embedding_cache/embedding_cache_utils.h"
#include "pybind_api/ir/tensor_index_py.h"
#include "include/common/profiler.h"
#include "runtime/hardware/device_context_manager.h"
#include "runtime/pynative/op_executor.h"
#include "runtime/pipeline/pipeline.h"
#include "include/backend/mbuf_device_address.h"
#include "pybind_api/ir/tensor_func_reg.h"
#include "utils/ordered_set.h"

namespace mindspore {
namespace pynative::autograd {
struct RegisterHook {
  uint64_t static RegisterTensorBackwardHook(const tensor::Tensor &tensor, const py::function &hook);
  static void RemoveTensorBackwardHook(uint64_t id);
};
}  // namespace pynative::autograd
namespace tensor {
namespace {
struct TensorToNumpyRegister {
  TensorToNumpyRegister() { python_adapter::PyAdapterCallback::SetTensorToNumpyHandler(tensor::TensorPy::AsNumpy); }
} callback_register;

device::DeviceContext *GetDeviceCtx(const std::string &to) {
  const auto &device = MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  if (to != "CPU" && to != device) {
    MS_LOG(EXCEPTION) << "The value of 'to' should be same with device, bug got to:" << to << ", device: " << device;
  }
  auto device_ctx = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {device, MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
  MS_EXCEPTION_IF_NULL(device_ctx);

  device_ctx->Initialize();
  return device_ctx;
}
}  // namespace
constexpr ssize_t kPyBufItemSize1 = 1;
constexpr ssize_t kPyBufItemSize2 = 2;
constexpr ssize_t kPyBufItemSize4 = 4;
constexpr ssize_t kPyBufItemSize8 = 8;

static TypeId GetDataType(const py::buffer_info &buf) {
  if (buf.format.size() == 1) {
    switch (buf.format.front()) {
      case 'e':
      case 'f':
      case 'd':
        switch (buf.itemsize) {
          case kPyBufItemSize2:
            return TypeId::kNumberTypeFloat16;
          case kPyBufItemSize4:
            return TypeId::kNumberTypeFloat32;
          case kPyBufItemSize8:
            return TypeId::kNumberTypeFloat64;
        }
        break;
      case 'b':
      case 'h':
      case 'i':
      case 'l':
      case 'q':
        switch (buf.itemsize) {
          case kPyBufItemSize1:
            return TypeId::kNumberTypeInt8;
          case kPyBufItemSize2:
            return TypeId::kNumberTypeInt16;
          case kPyBufItemSize4:
            return TypeId::kNumberTypeInt32;
          case kPyBufItemSize8:
            return TypeId::kNumberTypeInt64;
          default:
            break;
        }
        break;
      case 'B':
      case 'H':
      case 'I':
      case 'L':
      case 'Q':
        switch (buf.itemsize) {
          case kPyBufItemSize1:
            return TypeId::kNumberTypeUInt8;
          case kPyBufItemSize2:
            return TypeId::kNumberTypeUInt16;
          case kPyBufItemSize4:
            return TypeId::kNumberTypeUInt32;
          case kPyBufItemSize8:
            return TypeId::kNumberTypeUInt64;
          default:
            break;
        }
        break;
      case '?':
        return TypeId::kNumberTypeBool;
      case 'E':
        return TypeId::kNumberTypeBFloat16;
      default:
        break;
    }
  } else if (buf.format.size() >= 2) {
    // Support np.str_ dtype, format: {x}w. {x} is a number that means the maximum length of the string items.
    if (buf.format.back() == 'w' || buf.format.back() == 's') {
      return TypeId::kObjectTypeString;
    } else if (buf.format == "Zf") {
      return TypeId::kNumberTypeComplex64;
    } else if (buf.format == "Zd") {
      return TypeId::kNumberTypeComplex128;
    }
  }
  MS_LOG(WARNING) << "Unsupported DataType format " << buf.format << ", item size " << buf.itemsize;
  return TypeId::kTypeUnknown;
}

static std::string GetPyTypeFormat(TypeId data_type) {
  switch (data_type) {
    case TypeId::kNumberTypeFloat16:
      return "e";
    case TypeId::kNumberTypeBFloat16:
      return "E";
    case TypeId::kNumberTypeFloat32:
      return py::format_descriptor<float>::format();
    case TypeId::kNumberTypeFloat64:
      return py::format_descriptor<double>::format();
    case TypeId::kNumberTypeUInt8:
      return py::format_descriptor<uint8_t>::format();
    case TypeId::kNumberTypeUInt16:
      return py::format_descriptor<uint16_t>::format();
    case TypeId::kNumberTypeUInt32:
      return py::format_descriptor<uint32_t>::format();
    case TypeId::kNumberTypeUInt64:
      return py::format_descriptor<uint64_t>::format();
    case TypeId::kNumberTypeInt4:
    case TypeId::kNumberTypeInt8:
      return py::format_descriptor<int8_t>::format();
    case TypeId::kNumberTypeInt16:
      return py::format_descriptor<int16_t>::format();
    case TypeId::kNumberTypeInt:
    case TypeId::kNumberTypeInt32:
      return py::format_descriptor<int32_t>::format();
    case TypeId::kNumberTypeInt64:
      return py::format_descriptor<int64_t>::format();
    case TypeId::kNumberTypeBool:
      return py::format_descriptor<bool>::format();
    case TypeId::kObjectTypeString:
      return py::format_descriptor<uint8_t>::format();
    case TypeId::kNumberTypeComplex64:
      return py::format_descriptor<std::complex<float>>::format();
    case TypeId::kNumberTypeComplex128:
      return py::format_descriptor<std::complex<double>>::format();
    case TypeId::kMetaTypeType:
    case TypeId::kMetaTypeEllipsis:
    default:
      MS_LOG(WARNING) << "Unsupported DataType " << data_type << ".";
      return "";
  }
}

static bool IsCContiguous(const py::array &input) {
  auto flags = static_cast<unsigned int>(input.flags());
  return (flags & static_cast<unsigned int>(pybind11::detail::npy_api::NPY_ARRAY_C_CONTIGUOUS_)) != 0;
}

// TensorDataNumpy implements TensorData using numpy array.
class TensorDataNumpy : public TensorData {
 public:
  explicit TensorDataNumpy(py::buffer_info &&buffer) : buffer_(std::make_unique<py::buffer_info>(std::move(buffer))) {}

  ~TensorDataNumpy() override {
    py::gil_scoped_acquire acquire;
    buffer_.reset();
  }

  /// Total number of elements.
  ssize_t size() const override { return buffer()->size; }

  /// Byte size of a single element.
  ssize_t itemsize() const override { return buffer()->itemsize; }

  /// Total number of bytes.
  ssize_t nbytes() const override { return buffer()->itemsize * buffer()->size; }

  /// Number of dimensions.
  ssize_t ndim() const override { return buffer()->ndim; }

  /// Data pointer.
  void *data() override { return buffer_data(); }

  const void *const_data() const override { return buffer()->ptr; }

  bool is_sub_data() const override { return false; }

  bool has_sub_data() const override { return false; }

  bool is_from_numpy() const override { return true; }

  const std::vector<ssize_t> &shape() const { return buffer()->shape; }

  /// To string.
  std::string ToString(const TypeId, const ShapeVector &, bool use_comma) const override {
    py::gil_scoped_acquire gil_acquire;
    if (use_comma) {
      // Call python np.array2string(data_, separator=', ') to convert string with comma.
      py::dict kwargs;
      kwargs["separator"] = ", ";
      auto np = py::module::import("numpy");
      auto array2string = np.attr("array2string");
      return py::str(array2string(py_array(), **kwargs));
    }
    // without comma.
    return py::str(py_array());
  }

  /// py::array object. by default, use py::str() as the dummy owner to prevent data copy.
  py::array py_array(const py::handle &owner = py::str()) const {
    py::gil_scoped_acquire acquire;
    py::dtype np_dtype =
      (buffer()->format == "E") ? py::detail::npy_format_descriptor<bfloat16>::dtype() : py::dtype(*buffer());
    return py::array(np_dtype, buffer()->shape, buffer()->strides, buffer()->ptr, owner);
  }

 private:
  void *buffer_data() const { return buffer_->ptr; }
  std::unique_ptr<py::buffer_info> const &buffer() const {
    MS_EXCEPTION_IF_NULL(buffer_);
    return buffer_;
  }

  // The internal buffer.
  std::unique_ptr<py::buffer_info> buffer_;
};

// This class is uesd to get huge tensor data from persistent storage. Tensor data can be got by slice.
// It used at extend embedding to persistent storage.
class PersistentTensorDataNumpy : public TensorDataNumpy {
 public:
  explicit PersistentTensorDataNumpy(py::buffer_info &&buffer, int slice_num)
      : TensorDataNumpy(std::move(buffer)), slice_num_(slice_num) {}

  ~PersistentTensorDataNumpy() override = default;

  // Fill data with a special slice tensor data. It will read data from persistent storage.
  void FillSliceData(const int32_t param_key, const int slice_index) {
    if (slice_index >= slice_num_) {
      MS_LOG(ERROR) << "Slice index is out of range, index: " << slice_index;
      return;
    }
    auto emb_store = embedding_storage_manager.Get(param_key);
    MS_EXCEPTION_IF_NULL(emb_store);

    size_t first_dim = (size_t)SliceDataShape()[0];
    size_t start_key = slice_index * first_dim;
    std::vector<int> keys(first_dim);
    std::iota(keys.begin(), keys.end(), start_key);
    if (!emb_store->Get({keys.data(), first_dim * sizeof(int)}, {this->data(), LongToSize(this->nbytes())})) {
      MS_LOG(EXCEPTION) << "Failed to get data from embedding store!";
    }
  }

  const std::vector<ssize_t> &SliceDataShape() const { return this->shape(); }

  // Get total silce num of tensor data.
  int slice_num() const { return slice_num_; }

  bool is_persistent_data() const override { return true; }

 private:
  int slice_num_{1};
};

py::buffer_info TensorPy::GetPyBufferFromPyArray(const py::array &input) {
  py::buffer_info buf;
  auto descr = py::detail::array_descriptor_proxy(py::detail::array_proxy(input.ptr())->descr);
  // For bfloat16, modify descr->type_num to support acquiring buffer_info from numpy.
  if (descr->type == 'E') {
    // convert descr->type_num from E(NPY_BFLOAT16) to H(NPY_USHORT)
    const int NPY_USHORT = 4;
    int orig_type_num = descr->type_num;
    descr->type_num = NPY_USHORT;
    // acquire buffer_info with type of NPY_USHORT
    buf = input.request();
    // convert buffer_info.format from H(NPY_USHORT) to E(NPY_BFLOAT16)
    buf.format = "E";
    // change back descr->type_num
    descr->type_num = orig_type_num;
  } else {
    buf = input.request();
  }
  return buf;
}

TensorPtr TensorPy::MakeTensor(const py::array &input, const TypePtr &type_ptr) {
  py::gil_scoped_acquire acquire;
  // Get input buffer info.
  py::buffer_info buf = TensorPy::GetPyBufferFromPyArray(input);
  // Check data types.
  auto data_type = type_ptr ? type_ptr->type_id() : TypeId::kTypeUnknown;
  auto buf_type = GetDataType(buf);
  if (buf_type == TypeId::kTypeUnknown && data_type == TypeId::kTypeUnknown) {
    MS_LOG(EXCEPTION) << "Unsupported tensor type!";
  }
  MS_LOG(DEBUG) << "data_type: " << data_type << ", buf_type: " << buf_type;
  if (data_type == TypeId::kObjectTypeString || buf_type == TypeId::kObjectTypeString) {
    return TensorPy::MakeTensorOfNumpy(input);
  }
  // Use buf type as data type if type_ptr not set.
  if (data_type == TypeId::kTypeUnknown) {
    data_type = buf_type;
  }
  // Convert input array to C contiguous if need.
  std::unique_ptr<char[]> tmp_buf;
  if (!IsCContiguous(input)) {
    Py_buffer pybuf;
    if (PyObject_GetBuffer(input.ptr(), &pybuf, PyBUF_ANY_CONTIGUOUS) != 0) {
      MS_LOG(EXCEPTION) << "Failed to get buffer from the input!";
    }
    tmp_buf = std::make_unique<char[]>(pybuf.len);
    if (PyBuffer_ToContiguous(tmp_buf.get(), &pybuf, pybuf.len, 'C') != 0) {
      MS_LOG(EXCEPTION) << "Can't copy numpy.ndarray to a contiguous buffer.";
    }
    PyBuffer_Release(&pybuf);
    buf.ptr = tmp_buf.get();
  }
  // Get tensor shape.
  ShapeVector shape(buf.shape.begin(), buf.shape.end());
  if (data_type == buf_type) {
    // Use memory copy if input data type is the same as the required type.
    return std::make_shared<Tensor>(data_type, shape, buf.ptr, buf.size * buf.itemsize);
  }
  // Create tensor with data type converted.
  return std::make_shared<Tensor>(data_type, shape, buf.ptr, buf_type);
}

/// Creates a Tensor from a numpy array without copy
TensorPtr TensorPy::MakeTensorOfNumpy(const py::array &input) {
  py::gil_scoped_acquire acquire;
  // Check format.
  if (!IsCContiguous(input)) {
    MS_LOG(EXCEPTION) << "Array should be C contiguous.";
  }
  // Get input buffer info.
  py::buffer_info buf = TensorPy::GetPyBufferFromPyArray(input);
  // Get tensor dtype and check it.
  auto dtype = GetDataType(buf);
  if (dtype == TypeId::kTypeUnknown) {
    MS_LOG(EXCEPTION) << "Unsupported data type!";
  }
  // Get tensor shape.
  ShapeVector shape(buf.shape.begin(), buf.shape.end());
  // Make a tensor with shared data with numpy array.
  auto tensor_data = std::make_shared<TensorDataNumpy>(std::move(buf));
  return std::make_shared<Tensor>(dtype, shape, tensor_data);
}

/// Creates a Tensor from a numpy array without copy, use persistent tensor data
TensorPtr TensorPy::MakePersistentDataTensorOfNumpy(const py::array &input, const py::int_ slice_num) {
  py::gil_scoped_acquire acquire;
  // Check format.
  if (!IsCContiguous(input)) {
    MS_LOG(EXCEPTION) << "Array should be C contiguous.";
  }
  // Get input buffer info.
  py::buffer_info buf = TensorPy::GetPyBufferFromPyArray(input);
  // Get tensor dtype and check it.
  auto dtype = GetDataType(buf);
  if (dtype == TypeId::kTypeUnknown) {
    MS_LOG(EXCEPTION) << "Unsupported data type!";
  }
  // Get tensor shape.
  ShapeVector shape(buf.shape.begin(), buf.shape.end());
  // Make a tensor with shared data with numpy array.
  auto tensor_data = std::make_shared<PersistentTensorDataNumpy>(std::move(buf), static_cast<int>(slice_num));
  return std::make_shared<Tensor>(dtype, shape, tensor_data);
}

void TensorPy::SetUserData(const Tensor &tensor, const py::str &key, const py::object &value) {
  const std::string name = key.cast<std::string>();
  const auto &primitive_data = std::make_shared<TensorPyUserData>();
  primitive_data->obj = value;
  const_cast<Tensor &>(tensor).set_user_data<TensorPyUserData>(name, primitive_data);
}

py::object TensorPy::GetUserData(const Tensor &tensor, const py::str &key) {
  const std::string name = key.cast<std::string>();
  const auto primitive_data = tensor.user_data<TensorPyUserData>(name);
  if (primitive_data == nullptr) {
    return py::none();
  }
  return primitive_data->obj;
}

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

static py::buffer_info GetPyBufferInfo(const Tensor &tensor) {
  std::vector<ssize_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<ssize_t> strides = GetStrides(shape, tensor.data().itemsize());
  return py::buffer_info{
    tensor.data_c(), tensor.data().itemsize(), GetPyTypeFormat(tensor.data_type()), tensor.DataDim(), shape, strides};
}

py::tuple TensorPy::GetPyTupleShape(const Tensor &tensor) {
  auto &shape = tensor.shape();
  py::tuple dims(shape.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = py::int_(shape[i]);
  }
  return dims;
}

py::tuple TensorPy::GetPyTupleStrides(const Tensor &tensor) {
  std::vector<ssize_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<ssize_t> strides = GetStrides(shape, tensor.data().itemsize());
  py::tuple py_strides(strides.size());
  for (size_t i = 0; i < strides.size(); ++i) {
    py_strides[i] = py::int_(strides[i]);
  }
  return py_strides;
}

py::int_ TensorPy::GetPyItemSize(const Tensor &tensor) { return tensor.data().itemsize(); }

py::int_ TensorPy::GetPyNBytes(const Tensor &tensor) { return tensor.data().nbytes(); }

template <typename T>
void MemCopyFromCacheToHost(void *hashmap_addr, void *host_addr, void *cache_addr, size_t host_max, size_t cache_max,
                            size_t hashmap_size, size_t col_size) {
  auto host_data = static_cast<char *>(host_addr);
  auto cache_data = static_cast<char *>(cache_addr);
  auto hashmap_data = static_cast<HashmapEntry<T> *>(hashmap_addr);
  // default param type float
  const size_t param_type_size = 4;
  size_t single_col_bytes = param_type_size * col_size;
  for (size_t i = 0; i < hashmap_size; ++i) {
    if (!hashmap_data[i].IsEmpty()) {
      size_t host_offset = single_col_bytes * LongToSize(hashmap_data[i].key_);
      size_t cache_offset = single_col_bytes * LongToSize(hashmap_data[i].value_);
      if (cache_offset + single_col_bytes <= cache_max) {
        auto ret =
          memcpy_s(host_data + host_offset, host_max - host_offset, cache_data + cache_offset, single_col_bytes);
        if (ret != 0) {
          MS_LOG(EXCEPTION) << "Memcpy failed.";
        }
      }
    }
  }
  MS_LOG(INFO) << "Memcpy from cache to host success!";
}

void TensorPy::FlushFromCache(const Tensor &tensor) {
  py::gil_scoped_release gil_release;
  tensor.data_sync();

  if (tensor.cache_enable()) {
    MS_LOG(INFO) << tensor.ToString() << " is cache enable.";
    auto hashmap_tensor_ptr = tensor.hashmap_tensor_ptr();
    auto cache_tensor_ptr = tensor.cache_tensor_ptr();
    if (hashmap_tensor_ptr != nullptr && cache_tensor_ptr != nullptr) {
      hashmap_tensor_ptr->data_sync();
      cache_tensor_ptr->data_sync();
      auto hashmap_size = hashmap_tensor_ptr->shape_c()[0];
      auto host_shape = tensor.shape_c();
      auto cache_shape = cache_tensor_ptr->shape_c();
      if (host_shape.size() != 2 && cache_shape.size() != 2 && host_shape[1] != cache_shape[1]) {
        MS_LOG(EXCEPTION) << "Got host shape and cache shape invalid."
                          << "host shape:" << host_shape << ", cache shape:" << cache_shape;
      }
      auto host_data_max_size = static_cast<size_t>(tensor.Size());
      auto cache_data_max_size = static_cast<size_t>(cache_tensor_ptr->Size());
      auto hashmap_data_type = hashmap_tensor_ptr->data_type();
      if (hashmap_data_type == TypeId::kNumberTypeInt32) {
        MemCopyFromCacheToHost<int32_t>(hashmap_tensor_ptr->data_c(), tensor.data_c(), cache_tensor_ptr->data_c(),
                                        host_data_max_size, cache_data_max_size, hashmap_size, host_shape[1]);
      } else if (hashmap_data_type == TypeId::kNumberTypeInt64) {
        MemCopyFromCacheToHost<int32_t>(hashmap_tensor_ptr->data_c(), tensor.data_c(), cache_tensor_ptr->data_c(),
                                        host_data_max_size, cache_data_max_size, hashmap_size, host_shape[1]);
      } else {
        MS_LOG(ERROR) << "Hashmap dtype only suppotr int32, in64.";
      }
    }
  }
}

py::bytes TensorPy::GetBytes(const Tensor &tensor) {
  py::gil_scoped_acquire acquire;
  if (tensor.get_copy_done_flag()) {
    const_cast<Tensor &>(tensor).set_copy_done_flag(false);
    return py::bytes(static_cast<const char *>(tensor.data_c()), tensor.Size());
  }
  tensor.data_sync();
  return py::bytes(static_cast<const char *>(tensor.data_c()), tensor.Size());
}

void CopyFromBuffer(char *dst, size_t dst_size, const char *src, size_t src_size, TypeId data_type) {
  bool fp16_in_fp32 = (data_type == TypeId::kNumberTypeBFloat16) && (dst_size * 2 == src_size);
  if (fp16_in_fp32) {
    int elem_num = static_cast<int>(src_size / sizeof(float));
    for (int i = 0; i < elem_num; ++i) {
      auto dst_ptr = static_cast<char *>(dst + i * sizeof(bfloat16));
      auto src_ptr = static_cast<const char *>(src + sizeof(bfloat16) + i * sizeof(float));
      errno_t ret = memcpy_s(dst_ptr, sizeof(bfloat16), src_ptr, sizeof(bfloat16));
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "Failed to copy the memory to new tensor:" << ret;
      }
    }
  } else {
    size_t remain_size = src_size;
    auto dst_ptr = dst;
    auto src_ptr = src;
    while (remain_size > SECUREC_MEM_MAX_LEN) {
      auto ret = memcpy_s(dst_ptr, SECUREC_MEM_MAX_LEN, src_ptr, SECUREC_MEM_MAX_LEN);
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "Failed to copy the memory to new tensor" << ret;
      }
      remain_size -= SECUREC_MEM_MAX_LEN;
      dst_ptr += SECUREC_MEM_MAX_LEN;
      src_ptr += SECUREC_MEM_MAX_LEN;
    }
    if (remain_size != 0U) {
      auto ret = memcpy_s(dst_ptr, remain_size, src_ptr, remain_size);
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "Failed to copy the memory to new tensor" << ret;
      }
    }
  }
}

TensorPtr TensorPy::ConvertBytesToTensor(const py::bytes &bytes_obj, const py::tuple &dims, const TypePtr &type_ptr) {
  ShapeVector shape;
  for (size_t i = 0; i < dims.size(); ++i) {
    shape.push_back(dims[i].cast<int>());
  }
  TypeId data_type = type_ptr ? type_ptr->type_id() : TypeId::kTypeUnknown;
  tensor::TensorPtr tensor = std::make_shared<tensor::Tensor>(data_type, shape);
  const char *tensor_buf = PYBIND11_BYTES_AS_STRING(bytes_obj.ptr());
  char *tensor_data_buf = reinterpret_cast<char *>(tensor->data_c());
  CopyFromBuffer(tensor_data_buf, tensor->Size(), tensor_buf, PYBIND11_BYTES_SIZE(bytes_obj.ptr()), data_type);
  return tensor;
}

py::object TensorPy::Item(const Tensor &tensor) {
  auto tensor_element_count = tensor.data().size();
  if (tensor_element_count != 1) {
    MS_EXCEPTION(ValueError) << "For tensor.item, the size of tensor should be 1, but got " << tensor_element_count
                             << ".";
  }
  tensor.data_sync();
  auto data_type = tensor.data_type();
  auto data = tensor.data_c();
  switch (data_type) {
    case TypeId::kNumberTypeInt8:
      return py::cast(*static_cast<int8_t *>(data));
    case TypeId::kNumberTypeUInt8:
      return py::cast(*static_cast<uint8_t *>(data));
    case TypeId::kNumberTypeInt16:
      return py::cast(*static_cast<int16_t *>(data));
    case TypeId::kNumberTypeUInt16:
      return py::cast(*static_cast<uint16_t *>(data));
    case TypeId::kNumberTypeInt:
    case TypeId::kNumberTypeInt32:
      return py::cast(*static_cast<int *>(data));
    case TypeId::kNumberTypeUInt32:
      return py::cast(*static_cast<uint32_t *>(data));
    case TypeId::kNumberTypeInt64:
      return py::cast(*static_cast<int64_t *>(data));
    case TypeId::kNumberTypeUInt64:
      return py::cast(*static_cast<uint64_t *>(data));
    case TypeId::kNumberTypeFloat:
    case TypeId::kNumberTypeFloat32:
      return py::cast(*static_cast<float *>(data));
    case TypeId::kNumberTypeDouble:
    case TypeId::kNumberTypeFloat64:
      return py::cast(*static_cast<double *>(data));
    case TypeId::kNumberTypeBFloat16:
      return py::cast(*static_cast<bfloat16 *>(data));
    case TypeId::kNumberTypeBool:
      return py::cast(*static_cast<bool *>(data));
    default:
      MS_EXCEPTION(TypeError) << "Not support tensor data type: " << data_type << ".";
      return py::none();
  }
}

py::object TensorPy::ItemWithIndex(const Tensor &tensor, const int index) {
  auto tensor_element_count = tensor.data().size();
  if (tensor_element_count <= index) {
    MS_EXCEPTION(IndexError) << "Out of the length of tensor. Tensor length is: " << tensor_element_count
                             << " but got index: " << index << ".";
  }
  tensor.data_sync();
  auto data_type = tensor.data_type();
  auto data = tensor.data_c();
  switch (data_type) {
    case TypeId::kNumberTypeInt8:
      return py::cast(*(static_cast<int8_t *>(data) + index));
    case TypeId::kNumberTypeUInt8:
      return py::cast(*(static_cast<uint8_t *>(data) + index));
    case TypeId::kNumberTypeInt16:
      return py::cast(*(static_cast<int16_t *>(data) + index));
    case TypeId::kNumberTypeUInt16:
      return py::cast(*(static_cast<uint16_t *>(data) + index));
    case TypeId::kNumberTypeInt:
    case TypeId::kNumberTypeInt32:
      return py::cast(*(static_cast<int *>(data) + index));
    case TypeId::kNumberTypeUInt32:
      return py::cast(*(static_cast<uint32_t *>(data) + index));
    case TypeId::kNumberTypeInt64:
      return py::cast(*(static_cast<int64_t *>(data) + index));
    case TypeId::kNumberTypeUInt64:
      return py::cast(*(static_cast<uint64_t *>(data) + index));
    case TypeId::kNumberTypeFloat:
    case TypeId::kNumberTypeFloat32:
      return py::cast(*(static_cast<float *>(data) + index));
    case TypeId::kNumberTypeDouble:
    case TypeId::kNumberTypeFloat64:
      return py::cast(*(static_cast<double *>(data) + index));
    case TypeId::kNumberTypeBFloat16:
      return py::cast(*(static_cast<bfloat16 *>(data) + index));
    case TypeId::kNumberTypeBool:
      return py::cast(*(static_cast<bool *>(data) + index));
    default:
      MS_EXCEPTION(TypeError) << "Not support tensor data type: " << data_type << ".";
      return py::none();
  }
}

py::object TensorPy::ItemWithTupleIndex(const Tensor &tensor, const py::tuple &index) {
  int flatten_index = 0;
  const ShapeVector &shape = tensor.shape();
  const size_t shape_size = shape.size();
  if (shape_size != index.size()) {
    MS_EXCEPTION(ValueError) << "The shape of input index should be equal to the shape of tensor: " << shape_size
                             << " But the shape of input index is: " << index.size() << ".";
  }
  vector<int> element_count_for_dim(shape_size, 0);
  element_count_for_dim[shape_size - 1] = 1;
  for (int i = shape_size - 2; i >= 0; i--) {
    element_count_for_dim[i] = shape[i + 1] * element_count_for_dim[i + 1];
  }
  for (size_t i = 0; i < shape_size; ++i) {
    flatten_index += (index[i].cast<int>() * element_count_for_dim[i]);
  }
  if (typeid(flatten_index) != typeid(int)) {
    MS_EXCEPTION(TypeError) << "index type should be int. But input index is: " << index;
  }
  return ItemWithIndex(tensor, flatten_index);
}

py::array TensorPy::SyncAsNumpy(const Tensor &tensor) {
  runtime::ProfilerStageRecorder recorder(runtime::ProfilerStage::kAsnumpy);
  // Asnumpy should be a read-only operation and should not modify the original Tensor.
  if (tensor.need_pipeline_sync()) {
    runtime::Pipeline::Get().WaitAll();
  }
  Tensor tensor_for_copy(tensor);
  {
    py::gil_scoped_release gil_release;

    // BFloat16 may not be supported in numpy.
    std::string numpy_version = np_dtypes::GetNumpyVersion();
    std::string minimum_numpy_version = np_dtypes::GetMinimumSupportedNumpyVersion();
    if (tensor.data_type() == kNumberTypeBFloat16 && !np_dtypes::NumpyVersionValid(numpy_version)) {
      MS_EXCEPTION(TypeError) << "For asnumpy, the numpy bfloat16 data type is supported in Numpy versions "
                              << minimum_numpy_version << " to " << minimum_numpy_version[0] << ".x.x, but got "
                              << numpy_version << ", please upgrade numpy version.";
    }

    // To be deleted
    if (!tensor.get_copy_done_flag()) {
      tensor_for_copy.data_sync();
    }
    const_cast<Tensor &>(tensor).set_copy_done_flag(false);

    // To be deleted
    // Release device address of graph output tensor.
    if (tensor.need_release_device_mem()) {
      const_cast<Tensor &>(tensor).set_device_address(nullptr);
    }
  }
  return AsNumpy(tensor_for_copy);
}

py::array TensorPy::AsNumpy(const Tensor &tensor) {
  // Use TensorData as the owner to prevent use-after-free problem.
  // We can NOT use Tensor as the owner since its TensorData may change
  // by other operations such as AssignValue().
  py::gil_scoped_acquire acquire;
  py::object owner = py::cast(tensor.data_ptr());
  auto data_numpy = dynamic_cast<const TensorDataNumpy *>(&tensor.data());
  if (data_numpy != nullptr) {
    // Return internal numpy array if tensor data is implemented base on it.
    return data_numpy->py_array(owner);
  }
  // Otherwise, create numpy array by buffer protocol.
  auto info = GetPyBufferInfo(tensor);
  py::dtype np_dtype = (tensor.data_type() == kNumberTypeBFloat16)
                         ? py::detail::npy_format_descriptor<bfloat16>::dtype()
                         : py::dtype(info);
  return py::array(np_dtype, info.shape, info.strides, info.ptr, owner);
}

void TensorPy::Offload(const Tensor &tensor) {
  py::gil_scoped_release gil_release;
  tensor.data_sync();

  // Release device address of graph output tensor.
  const_cast<Tensor &>(tensor).set_device_address(nullptr);
}

void TensorPy::SetDeviceAddress(const Tensor &tensor, uintptr_t addr, const ShapeVector &shape,
                                const TypePtr type_ptr) {
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice) {
    MS_LOG(EXCEPTION) << "set_device_address now only support Ascend backend!";
  }
  uint32_t device_id = MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);

  if (type_ptr == nullptr) {
    MS_LOG(EXCEPTION) << "Dtype to be set is nullptr.";
  }

  TypeId data_type = type_ptr->type_id();
  if (data_type != tensor.data_type()) {
    MS_LOG(EXCEPTION) << "Dtype to be set is not euqal with the tensor's, then tensor's dtype is" << tensor.data_type();
  }

  if (shape != tensor.shape()) {
    MS_LOG(EXCEPTION) << "Shape to be set is not euqal with the tensor's, then tensor's shape is" << tensor.shape();
  }

  void *data = reinterpret_cast<void *>(addr);
  size_t elem_num = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    elem_num *= shape[i];
  }
  auto data_size = elem_num * GetDataTypeSize(data_type);
  auto device_sync_ = tensor.device_address();
  if (device_sync_ == nullptr) {
    auto device_address =
      std::make_shared<device::MbufDeviceAddress>(data, data_size, shape, data_type, kAscendDevice, device_id);
    const_cast<Tensor &>(tensor).set_device_address(device_address);
  } else {
    auto device_address = std::dynamic_pointer_cast<device::MbufDeviceAddress>(device_sync_);
    device_address->SetData(data);
  }
}

TensorPtr TensorPy::MoveTo(const Tensor &self, const std::string &to, bool blocking) {
  py::gil_scoped_release gil_release;
  MS_LOG(INFO) << "Try move tensor to " << to;
  auto context = GetDeviceCtx(to);
  MS_EXCEPTION_IF_NULL(context);
  auto target_tensor = std::make_shared<tensor::Tensor>(self.data_type(), self.shape());
  target_tensor->set_device_address(nullptr);
  bool return_self = false;
  // make sure op execute end before data copy
  runtime::Pipeline::Get().WaitForward();
  context->device_res_manager_->MoveTo(std::make_shared<tensor::Tensor>(self), target_tensor, to, blocking,
                                       &return_self);
  if (return_self) {
    return std::make_shared<tensor::Tensor>(self);
  }
  return target_tensor;
}

py::array TensorPy::AsNumpyOfSlice(const Tensor &tensor, const int32_t param_key, const int slice_index) {
  py::gil_scoped_acquire acquire;
  py::object owner = py::cast(tensor.data_ptr());
  auto data_numpy = std::dynamic_pointer_cast<PersistentTensorDataNumpy>(tensor.data_ptr());
  MS_EXCEPTION_IF_NULL(data_numpy);

  data_numpy->FillSliceData(param_key, slice_index);

  // Return internal numpy array if tensor data is implemented base on it.
  // And persistent tensor data is only implemented base on numpy array.
  return data_numpy->py_array(owner);
}

py::object TensorPy::TensorGetItem(const py::object &self, const py::object &py_index) {
  static std::string config_static_shape = common::GetEnv("MS_PYNATIVE_CONFIG_STATIC_SHAPE");
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice ||
      MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE) == kGraphMode || config_static_shape == "1") {
    return self.attr("_getitem_origin")(py_index);
  }
  return self.attr("_getitem")(py_index);
}

py::object TensorPy::TensorSetItem(const py::object &self, const py::object &py_index, const py::object &py_value) {
  static std::string config_static_shape = common::GetEnv("MS_PYNATIVE_CONFIG_STATIC_SHAPE");
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice ||
      MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE) == kGraphMode || config_static_shape == "1") {
    return self.attr("_setitem_origin")(py_index, py_value);
  }
  return self.attr("_setitem")(py_index, py_value);
}

static ShapeVector GetShapeFromTuple(const py::tuple &tuple) {
  ShapeVector shape;
  const size_t size = tuple.size();
  shape.reserve(tuple.size());
  for (size_t i = 0; i < size; ++i) {
    shape.push_back(py::int_(tuple[i]));
  }
  return shape;
}

// ------------------------  Refactoring Tensor -----------------------------------------------------------------------
TensorPython::TensorPython(const py::dict &input) { tensorData = InitTensor(input); }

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
      indexOfParent(input.indexOfParent) {}

TensorPython::TensorPython(TypeId dataType, const ShapeVector &shape) {
  tensorData = std::make_shared<Tensor>(dataType, shape);
}

void TensorPython::SetInitializerFromPython(const py::dict &input) {
  if (!input.contains("init") || py::isinstance<py::none>(input["init"])) {
    return;
  }
  initializer_ = input["init"];
}

void TensorPython::SetConstArgFromPython(const py::dict &input) {
  if (!input.contains("const_arg") || py::isinstance<py::none>(input["const_arg"])) {
    return;
  }
  if (!PyBool_Check(input["const_arg"].ptr())) {
    throw std::invalid_argument("const_arg's type No Support!");
  }
  const_arg_flag_ = input["const_arg"].cast<bool>();
}

void TensorPython::SetDeviceFromPython(const py::dict &input) {
  if (!input.contains("device") || py::isinstance<py::none>(input["device"])) {
    return;
  }
  device = input["device"];
}

void TensorPython::SetSymbolicShapeFromPython(const py::dict &input) {
  if (!input.contains("symbolic_shape")) {
    return;
  }
  py::object obj = input["symbolic_shape"];
  if (py::isinstance<py::none>(obj) || !py::isinstance<py::list>(obj)) {
    return;
  }
  py::list objList = py::cast<py::list>(obj);
  if (objList.empty()) {
    return;
  }
  symbolicShape = obj;
}

const TypePtr TensorPython::SetDtypeFromPython(const py::dict &input) {
  if (!input.contains("dtype")) {
    return nullptr;
  }
  py::object obj = input["dtype"];
  if (py::isinstance<py::none>(obj)) {
    return nullptr;
  }
  if (!py::isinstance<Type>(obj)) {
    MS_EXCEPTION(TypeError) << "dtype should be mindspore Type, but got " << py::str(obj);
  }
  return obj.cast<TypePtr>();
}

const ShapeVector TensorPython::SetShapeFromPython(const py::dict &input) {
  ShapeVector shape;
  if (!input.contains("shape") || !py::isinstance<ShapeVector>(input["shape"])) {
    return shape;
  }
  shape = input["shape"].cast<ShapeVector>();
  return shape;
}

TensorPtr TensorPython::InitTensor(const py::dict &input) {
  SetInitializerFromPython(input);
  SetConstArgFromPython(input);
  SetDeviceFromPython(input);
  SetSymbolicShapeFromPython(input);

  TypePtr dtype = SetDtypeFromPython(input);
  TensorPtr output = nullptr;
  if (input.contains("input_data") && (!py::isinstance<py::none>(input["input_data"]))) {
    py::object inputObj = input["input_data"];
    if (py::isinstance<BaseTensor>(inputObj) || IsPyObjectTensor(inputObj)) {
      TensorPtr obj = ConvertPyObject2Tensor(inputObj);
      TypeId dataType = dtype != nullptr ? dtype->type_id() : kTypeUnknown;
      if (dataType == kTypeUnknown || obj->data_type() == dataType) {
        output = std::make_shared<Tensor>(*obj);
      } else {
        output = std::make_shared<Tensor>(*obj, dataType);
      }
    } else if (py::isinstance<py::float_>(inputObj) || py::isinstance<py::int_>(inputObj) ||
               py::isinstance<py::list>(inputObj) || py::isinstance<py::tuple>(inputObj) ||
               PyComplex_CheckExact(inputObj.ptr())) {
      output = TensorPy::MakeTensor(py::array(inputObj), dtype);
    } else if (py::isinstance<py::array>(inputObj)) {
      output = TensorPy::MakeTensor(inputObj, dtype);
    }
  } else {
    if (input.contains("shape") &&
        (py::isinstance<py::list>(input["shape"]) || py::isinstance<py::tuple>(input["shape"]))) {
      TypeId dataType = dtype != nullptr ? dtype->type_id() : TypeId::kNumberTypeFloat64;
      output = std::make_shared<Tensor>(dataType, GetShapeFromTuple(input["shape"]));
    } else {
      ShapeVector shape = SetShapeFromPython(input);
      output = std::make_shared<Tensor>(dtype->type_id(), shape);
    }
  }

  MS_EXCEPTION_IF_NULL(output);
  init_finished_flag_ = true;
  return output;
}

bool TensorPython::IsInitFinished() { return init_finished_flag_; }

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

TensorPythonPtr TensorPython::MakeTensorOfNumpy(const py::array &input) {
  auto tensor = TensorPy::MakeTensorOfNumpy(input);
  MS_EXCEPTION_IF_NULL(tensor);
  return std::make_shared<TensorPython>(tensor);
}

TensorPythonPtr TensorPython::MakePersistentDataTensorOfNumpy(const py::array &input, const py::int_ sliceNum) {
  auto tensor = TensorPy::MakePersistentDataTensorOfNumpy(input, sliceNum);
  MS_EXCEPTION_IF_NULL(tensor);
  return std::make_shared<TensorPython>(tensor);
}

TensorPythonPtr TensorPython::ConvertBytesToTensor(const py::bytes &bytesObj, const py::tuple &dims,
                                                   const TypePtr &typePtr) {
  auto tensor = TensorPy::ConvertBytesToTensor(bytesObj, dims, typePtr);
  MS_EXCEPTION_IF_NULL(tensor);
  return std::make_shared<TensorPython>(tensor);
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

void TensorPython::SetOffload() {
  auto tensor = GetTensor().get();
  TensorPy::Offload(*tensor);
}

py::bytes TensorPython::GetBytes() {
  auto tensor = GetTensor().get();
  return TensorPy::GetBytes(*tensor);
}

py::array TensorPython::SyncAsNumpy() const {
  auto tensor = GetTensor().get();
  return TensorPy::SyncAsNumpy(*tensor);
}

void TensorPython::FlushFromCache() {
  auto tensor = GetTensor().get();
  return TensorPy::FlushFromCache(*tensor);
}

py::array TensorPython::AsNumpyOfSlice(const int32_t param_key, int slice_index) {
  auto tensor = GetTensor().get();
  return TensorPy::AsNumpyOfSlice(*tensor, param_key, slice_index);
}

TensorPtr TensorPython::MoveTo(const std::string &to, bool blocking) {
  auto tensor = GetTensor().get();
  return TensorPy::MoveTo(*tensor, to, blocking);
}

void TensorPython::SetDeviceAddress(uintptr_t addr, const ShapeVector &shape, const TypePtr type_ptr) {
  auto tensor = GetTensor().get();
  TensorPy::SetDeviceAddress(*tensor, addr, shape, type_ptr);
}

bool TensorPython::CheckStub() { return Tensor::CheckStub(); }

ParamInfoPtr TensorPython::GetParamInfo() const { return GetTensor()->param_info(); }

void TensorPython::SetParamInfo(const ParamInfoPtr &paramInfo) {
  MS_EXCEPTION_IF_NULL(tensorData);
  GetTensor()->set_param_info(paramInfo);
}

const std::shared_ptr<TensorPython> TensorPython::GetFlattenTensor() { return flattenTensor; }

void TensorPython::SetFlattenTensor(const std::shared_ptr<TensorPython> tensor) {
  if (tensor == nullptr) {
    return;
  }
  flattenTensor = tensor;
}

bool TensorPython::IsFlattened(const TensorPythonPtrList &tensorpys) {
  TensorPtrList tensors;
  (void)std::transform(tensorpys.begin(), tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPythonPtr &p) { return p->GetTensor(); });
  return Tensor::IsFlattened(tensors);
}

TensorPythonPtrList TensorPython::FlattenTensors(const TensorPythonPtrList &tensorpys, size_t fusion_size) {
  TensorPtrList tensors;
  (void)std::transform(tensorpys.begin(), tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPythonPtr &p) { return p->GetTensor(); });
  TensorPtrList outTensors = Tensor::FlattenTensors(tensors, fusion_size);
  TensorPythonPtrList out;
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

TensorPythonPtrList TensorPython::GetFlattenedTensors(const TensorPythonPtrList &tensorpys) {
  TensorPtrList tensors;
  (void)std::transform(tensorpys.begin(), tensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPythonPtr &p) { return p->GetTensor(); });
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

size_t TensorPython::GetFusionSize(const TensorPythonPtrList &flatTensorpys) {
  TensorPtrList tensors;
  (void)std::transform(flatTensorpys.begin(), flatTensorpys.end(), std::back_inserter(tensors),
                       [](const TensorPythonPtr &p) { return p->GetTensor(); });
  return Tensor::GetFusionSize(tensors);
}

const size_t TensorPython::GetDataSize() const { return GetTensor()->DataSize(); }

void TensorPython::SetUserData(const py::str &key, const py::object &value) {
  auto tensor = GetTensor().get();
  TensorPy::SetUserData(*tensor, key, value);
}

const py::object TensorPython::GetUserData(const py::str &key) const {
  auto tensor = GetTensor().get();
  return TensorPy::GetUserData(*tensor, key);
}

uint64_t TensorPython::RegisterTensorBackwardHook(const py::function &hook) {
  auto tensor = GetTensor().get();
  return pynative::autograd::RegisterHook::RegisterTensorBackwardHook(*tensor, hook);
}

void *TensorPython::GetTensorDataObject() const { return GetTensor()->data_c(); }

const DeviceSyncPtr TensorPython::GetDeviceAddress() const { return GetTensor()->device_address(); }

void TensorPython::RemoveTensorBackwardHook(uint64_t handle_id) {
  pynative::autograd::RegisterHook::RemoveTensorBackwardHook(handle_id);
}

bool TensorPython::IsMSParameterOutput() const { return msParameterOutput; }

void TensorPython::SetMSParameterOutput(bool flag) { msParameterOutput = flag; }

py::object TensorPython::Item() {
  auto tensor = GetTensor().get();
  return TensorPy::Item(*tensor);
}

py::object TensorPython::ItemWithIndex(const int index) {
  auto tensor = GetTensor().get();
  return TensorPy::ItemWithIndex(*tensor, index);
}

py::object TensorPython::ItemWithTupleIndex(const py::tuple &index) {
  auto tensor = GetTensor().get();
  return TensorPy::ItemWithTupleIndex(*tensor, index);
}

bool IsPyObjectTensorPy(const py::handle &obj) { return py::isinstance<TensorPython>(obj); }

const TensorPythonPtr ConvertPyObject2TensorPy(const py::handle &obj) { return obj.cast<TensorPythonPtr>(); }

bool IsPyObjectTensor(const py::handle &obj) { return IsPyObjectTensorPy(obj) || py::isinstance<Tensor>(obj); }

const TensorPtr ConvertPyObject2Tensor(const py::handle &obj) {
  if (IsPyObjectTensorPy(obj)) {
    TensorPythonPtr tensorpy = ConvertPyObject2TensorPy(obj);
    return tensorpy->GetTensor();
  }

  if (py::isinstance<Tensor>(obj)) {
    return obj.cast<TensorPtr>();
  }

  return nullptr;
}

std::shared_ptr<TensorPython> TensorPy::InitTensorPython(const py::dict &input) {
  return std::make_shared<TensorPython>(input);
}

static PyObject *tensorModule = nullptr;
static std::mutex tensorMutex;
const py::object GetPythonTensor() {
  std::lock_guard<std::mutex> guard(tensorMutex);
  if (tensorModule == nullptr) {
    tensorModule = PyImport_ImportModule("mindspore.common.tensor");
  }
  return py::reinterpret_borrow<py::object>(tensorModule);
}

void RegTensorPyProperty(py::class_<TensorPython, std::shared_ptr<TensorPython>> *tensorClass) {
  tensorClass->def_property_readonly("init_finished", &TensorPython::IsInitFinished);
  tensorClass->def_property_readonly("tensor", &TensorPython::GetTensor);
  tensorClass->def_property("const_arg", &TensorPython::IsConstArg, &TensorPython::SetConstArg);
  tensorClass->def_property("init", &TensorPython::GetInitializer, &TensorPython::SetInitializer);
  tensorClass->def_property("virtual_flag", &TensorPython::IsVirtual, &TensorPython::SetVirtualFlag);
  tensorClass->def_property("device", &TensorPython::GetDevice, &TensorPython::SetDevice);
  tensorClass->def_property("parent_tensor_", &TensorPython::GetParentTensor, &TensorPython::SetParentTensor);
  tensorClass->def_property("index_of_parent_", &TensorPython::GetIndexOfParent, &TensorPython::SetIndexOfParent);
  tensorClass->def_property("init_flag", &TensorPython::IsInit, &TensorPython::SetInitFlag);
  tensorClass->def_property("adapter_flag", &TensorPython::IsAdapter, &TensorPython::SetAdapterFlag);
  tensorClass->def_property("_dtype", &TensorPython::GetDtype, &TensorPython::SetDtype);
  tensorClass->def_property("_shape", &TensorPython::GetPyTupleShape, &TensorPython::SetShape);
  tensorClass->def_property_readonly("dtype", &TensorPython::GetDtype);
  tensorClass->def_property_readonly("shape", &TensorPython::GetShape);
  tensorClass->def_property_readonly("_size", &TensorPython::GetDataSize);
  tensorClass->def_property_readonly("_itemsize", &TensorPython::GetPyItemSize);
  tensorClass->def_property_readonly("_nbytes", &TensorPython::GetPyNBytes);
  tensorClass->def_property_readonly("_strides", &TensorPython::GetPyTupleStrides);
  tensorClass->def_property_readonly("symbolic_shape", &TensorPython::GetSymbolicShape);
  tensorClass->def_property("param_info", &TensorPython::GetParamInfo, &TensorPython::SetParamInfo);
  tensorClass->def_property("__ms_parameter_output__", &TensorPython::IsMSParameterOutput,
                            &TensorPython::SetMSParameterOutput);
}

void RegTensorPyFunction(py::class_<TensorPython, std::shared_ptr<TensorPython>> *tensorClass) {
  tensorClass->def("_flatten_tensors", TensorPython::FlattenTensors, py::arg("fusion_size") = 0);
  tensorClass->def("setitem_index_info", TensorIndex::SetItemIndexInfo);
  tensorClass->def("getitem_index_info", TensorIndex::GetItemIndexInfo);
  tensorClass->def("_is_flattened", TensorPython::IsFlattened);
  tensorClass->def("_get_flattened_tensors", TensorPython::GetFlattenedTensors);
  tensorClass->def("_get_fusion_size", TensorPython::GetFusionSize);
  tensorClass->def("_is_test_stub", TensorPython::CheckStub);
  tensorClass->def("from_numpy", TensorPython::MakeTensorOfNumpy);
  tensorClass->def("persistent_data_from_numpy", TensorPython::MakePersistentDataTensorOfNumpy);
  tensorClass->def("get_bytes", &TensorPython::GetBytes);
  tensorClass->def("convert_bytes_to_tensor", TensorPython::ConvertBytesToTensor);
  tensorClass->def("asnumpy", &TensorPython::SyncAsNumpy);
  tensorClass->def("_flush_from_cache", &TensorPython::FlushFromCache);
  tensorClass->def("is_persistent_data", &TensorPython::IsPersistentData);
  tensorClass->def("asnumpy_of_slice_persistent_data", &TensorPython::AsNumpyOfSlice);
  tensorClass->def("is_init", &TensorPython::IsInit);
  tensorClass->def("set_init_flag", &TensorPython::SetInitFlag);
  tensorClass->def("dim", &TensorPython::DataDim);
  tensorClass->def("assign_value_cpp", py::overload_cast<const Tensor &>(&TensorPython::AssignValue));
  tensorClass->def("assign_value_cpp", py::overload_cast<const TensorPython &>(&TensorPython::AssignValue));
  tensorClass->def("set_dtype", &TensorPython::SetDtype);
  tensorClass->def("offload", &TensorPython::Offload);
  tensorClass->def("offload_file_path", &TensorPython::GetOffloadFilePath);
  tensorClass->def("move_to", &TensorPython::MoveTo);
  tensorClass->def("_set_user_data", &TensorPython::SetUserData);
  tensorClass->def("_get_user_data", &TensorPython::GetUserData);
  tensorClass->def("set_cast_dtype", &TensorPython::SetCastDtype, py::arg("dtype") = nullptr);
  tensorClass->def("data_sync", &TensorPython::DataSync);
  tensorClass->def("wait_pipeline", &TensorPython::ExecuteLazyTask);
  tensorClass->def("is_contiguous", &TensorPython::IsContiguous);
  tensorClass->def("stride", &TensorPython::GetStride);
  tensorClass->def("storage_offset", &TensorPython::GetStorageOffset);
  tensorClass->def("register_hook", &TensorPython::RegisterTensorBackwardHook);
  tensorClass->def("remove_hook", &TensorPython::RemoveTensorBackwardHook);
  tensorClass->def("__str__", &TensorPython::ToString);
  tensorClass->def("__repr__", &TensorPython::ToStringRepr);
  tensorClass->def("_offload", &TensorPython::SetOffload);
  tensorClass->def("set_device_address", &TensorPython::SetDeviceAddress);
  tensorClass->def("__getitem__", TensorPy::TensorGetItem);
  tensorClass->def("__setitem__", TensorPy::TensorSetItem);
  tensorClass->def("init_tensor", TensorPy::InitTensorPython);
  tensorClass->def(py::pickle(
    [](const TensorPython &t) {  // __getstate__
      /* Return a tuple that fully encodes the state of the object */
      return py::make_tuple(t.SyncAsNumpy());
    },
    [](const py::tuple &t) {  // __setstate__
      if (t.size() != 1) {
        throw std::runtime_error("Invalid state!");
      }
      /* Create a new C++ instance */
      py::dict param;
      param["input_data"] = t[0].cast<py::array>();
      return std::make_shared<TensorPython>(param);
    }));
  tensorClass->def("item", &TensorPython::Item, "get scalar from tensor, index is None");
  tensorClass->def("item", &TensorPython::ItemWithIndex, "get scalar from tensor, dtype of index is int");
  tensorClass->def("item", &TensorPython::ItemWithTupleIndex, "get scalar from tensor, dtype of index is tuple");
}

void RegTensorPy(const py::module *m) {
  auto tensorpyClass = py::class_<TensorPython, std::shared_ptr<TensorPython>>(*m, "TensorPython");
  tensorpyClass.def(py::init([](py::args &va, py::kwargs &kw) {
    MS_LOG(DEBUG) << "Input Parameter: py::args & py::kwargs";
    std::vector<std::vector<std::string>> name = {{"input_data", "object"}, {"dtype", "object"},  {"shape", "object"},
                                                  {"init", "object"},       {"internal", "bool"}, {"const_arg", "bool"},
                                                  {"device", "object"}};
    py::dict param;
    for (uint64_t i = 0; i < name.size(); i++) {
      if (name[i][1].compare("object") == 0) {
        param[name[i][0].c_str()] = py::none();
      }

      if (name[i][1].compare("bool") == 0) {
        param[name[i][0].c_str()] = false;
      }
    }
    for (uint64_t i = 0; i < va.size(); i++) {
      param[name[i][0].c_str()] = va[i];
    }

    for (uint64_t i = 0; i < name.size(); i++) {
      if (kw.contains(name[i][0])) {
        param[name[i][0].c_str()] = kw[name[i][0].c_str()];
      }
    }
    auto p = GetPythonTensor().attr("_init")(param["input_data"], param["dtype"], param["shape"], param["init"],
                                             param["internal"], param["const_arg"], param["device"]);
    return std::make_shared<TensorPython>(p);
  }));
  RegTensorPyProperty(&tensorpyClass);
  RegTensorPyFunction(&tensorpyClass);
  RegTensorFunc(&tensorpyClass);
}

void RegMetaTensor(const py::module *m) {
  // Define python MetaTensor class.
  (void)py::class_<MetaTensor, std::shared_ptr<MetaTensor>>(*m, "MetaTensor")
    .def(py::init<TypePtr, const ShapeVector>(), py::arg("dtype"), py::arg("shape"))
    .def_property_readonly("dtype", &MetaTensor::Dtype, "Get the MetaTensor's dtype.")
    .def_property_readonly("shape", &MetaTensor::shape, "Get the MetaTensor's shape.")
    .def_property("param_info", &MetaTensor::param_info, &MetaTensor::set_param_info)
    .def(py::pickle(
      [](const MetaTensor &t) {  // __getstate__
        /* Return a tuple that fully encodes the state of the object */
        return py::make_tuple(static_cast<int>(t.data_type()), t.shape());
      },
      [](const py::tuple &t) {  // __setstate__
        constexpr size_t expect_size = 2;
        if (t.size() != expect_size) {
          throw std::runtime_error("Invalid state!");
        }
        /* Create a new C++ instance */
        MetaTensor tensor(TypeId(t[0].cast<int>()), t[1].cast<ShapeVector>());
        return tensor;
      }));
  // Define TensorData as a python class so that ownership of tensor data can be managed.
  (void)py::class_<TensorData, TensorDataPtr>(*m, "_TensorData");
  // Define python Tensor class.
  // dtype should define before Tensor, because Tensor init depend dtype
  (void)py::class_<BaseTensor, MetaTensor, std::shared_ptr<BaseTensor>>(*m, "BaseTensor");
  auto tensor_class = py::class_<Tensor, BaseTensor, std::shared_ptr<Tensor>>(*m, "Tensor");
  tensor_class.def(py::init([](const Tensor &tensor) { return std::make_shared<Tensor>(tensor); }), py::arg("input"))
    .def(py::init([](const Tensor &tensor, const TypePtr &type_ptr) {
           TypeId data_type = type_ptr ? type_ptr->type_id() : kTypeUnknown;
           if (data_type == kTypeUnknown || tensor.data_type() == data_type) {
             return std::make_shared<Tensor>(tensor);
           }
           return std::make_shared<Tensor>(tensor, data_type);
         }),
         py::arg("input"), py::arg("dtype"))
    .def(py::init([](const BaseTensor &tensor) { return std::make_shared<Tensor>(tensor); }), py::arg("input"))
    .def(py::init([](const BaseTensor &tensor, const TypePtr &type_ptr) {
           TypeId data_type = type_ptr ? type_ptr->type_id() : kTypeUnknown;
           if (data_type == kTypeUnknown || tensor.data_type() == data_type) {
             return std::make_shared<Tensor>(tensor);
           }
           return std::make_shared<Tensor>(tensor, data_type);
         }),
         py::arg("input"), py::arg("dtype"))
    .def(py::init([](const TypePtr &type_ptr, const py::tuple &shape) {
           auto data_type = type_ptr ? type_ptr->type_id() : TypeId::kNumberTypeFloat64;
           return std::make_shared<Tensor>(data_type, GetShapeFromTuple(shape));
         }),
         py::arg("dtype"), py::arg("shape"))
    .def(py::init([](const TypePtr &type_ptr, const py::list &shape) {
           auto data_type = type_ptr ? type_ptr->type_id() : TypeId::kNumberTypeFloat64;
           return std::make_shared<Tensor>(data_type, GetShapeFromTuple(shape));
         }),
         py::arg("dtype"), py::arg("shape"))
    .def(
      py::init([](const py::array &input, const TypePtr &type_ptr) { return TensorPy::MakeTensor(input, type_ptr); }),
      py::arg("input"), py::arg("dtype") = nullptr)
    .def(py::init([](const py::float_ input, const TypePtr &type_ptr) {
           return TensorPy::MakeTensor(py::array(input), type_ptr);
         }),
         py::arg("input"), py::arg("dtype") = nullptr)
    .def(py::init([](const py::int_ input, const TypePtr &type_ptr) {
           return TensorPy::MakeTensor(py::array(input), type_ptr);
         }),
         py::arg("input"), py::arg("dtype") = nullptr)
    .def(py::init([](const py::list &input, const TypePtr &type_ptr) {
           return TensorPy::MakeTensor(py::array(input), type_ptr);
         }),
         py::arg("input"), py::arg("dtype") = nullptr)
    .def(py::init([](const py::tuple &input, const TypePtr &type_ptr) {
           return TensorPy::MakeTensor(py::array(input), type_ptr);
         }),
         py::arg("input"), py::arg("dtype") = nullptr)
    // We only suppot array/bool_/int_/float_/list/tuple/complex pybind objects as tensor input,
    // and array/bool_/int_/float_/list/tuple init will be matched above, other pybind objects
    // input will raise error except complex data type.
    .def(py::init([](const py::object &input, const TypePtr &type_ptr) {
           if (!PyComplex_CheckExact(input.ptr())) {
             MS_LOG(EXCEPTION) << "Unsupported tensor type: " << input.get_type();
           }
           return TensorPy::MakeTensor(py::array(input), type_ptr);
         }),
         py::arg("input"), py::arg("dtype") = nullptr)
    .def_property("init_flag", &Tensor::is_init, &Tensor::set_init_flag)
    .def_property("adapter_flag", &Tensor::is_adapter, &Tensor::set_adapter_flag)
    .def_property_readonly("_dtype", &Tensor::Dtype, R"mydelimiter(
                             Get the tensor's data type.

                             Returns:
                                 type, the data type of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.dtype
                                 Int32
                             )mydelimiter")
    .def_property("_shape", TensorPy::GetPyTupleShape, &Tensor::set_shape)
    .def_property_readonly("_size", &Tensor::DataSize, R"mydelimiter(
                             Get tensor's data size.

                             Returns:
                                 size_t, the size of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.size
                                 6
                             )mydelimiter")
    .def_property_readonly("_itemsize", TensorPy::GetPyItemSize, R"mydelimiter(
                             Get the tensor's length of one element in bytes.

                             Returns:
                                 itemsize, length of one element in bytes.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.itemsize
                                 4
                             )mydelimiter")
    .def_property_readonly("_nbytes", TensorPy::GetPyNBytes, R"mydelimiter(
                             Get the tensor's total number of bytes.

                             Returns:
                                 nbytes, total number of bytes taken by the tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.nbytes
                                 4
                             )mydelimiter")
    .def_property_readonly("_strides", TensorPy::GetPyTupleStrides, R"mydelimiter(
                             Get the tensor's tuple of bytes to step in each dimension
                             when traversing an array.

                             Returns:
                                 tuple[int], the strides of the tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.strides
                                 (4, 4)
                             )mydelimiter")
    .def("_flatten_tensors", Tensor::FlattenTensors, py::arg("fusion_size") = 0)
    .def("setitem_index_info", TensorIndex::SetItemIndexInfo)
    .def("getitem_index_info", TensorIndex::GetItemIndexInfo)
    .def("__getitem__", TensorPy::TensorGetItem)
    .def("__setitem__", TensorPy::TensorSetItem)
    .def("_is_flattened", Tensor::IsFlattened)
    .def("_get_flattened_tensors", Tensor::GetFlattenedTensors)
    .def("_get_fusion_size", Tensor::GetFusionSize)
    .def("_is_test_stub", Tensor::CheckStub)
    .def("item", &TensorPy::Item, "get scalar from tensor, index is None")
    .def("item", &TensorPy::ItemWithIndex, "get scalar from tensor, dtype of index is int")
    .def("item", &TensorPy::ItemWithTupleIndex, "get scalar from tensor, dtype of index is tuple")
    .def("from_numpy", TensorPy::MakeTensorOfNumpy, R"mydelimiter(
                             Creates a Tensor from a numpy.ndarray without copy.

                             Arg:
                                 array (numpy.ndarray): The input ndarray.

                             Returns:
                                 Tensor, tensor with shared data to input ndarray.

                             Examples:
                                 >>> a = np.ones((2, 3))
                                 >>> t = mindspore.Tensor.from_numpy(a)
                             )mydelimiter")
    .def("persistent_data_from_numpy", TensorPy::MakePersistentDataTensorOfNumpy, R"mydelimiter(
                             Creates a Tensor from a numpy.ndarray without copy.
                             Use persistent data tensor.

                             Arg:
                                 array (numpy.ndarray): The input ndarray.
                                 slice_num (int): The slice num of persistent data tensor.

                             Returns:
                                 Tensor, tensor with shared data to input ndarray.

                             Examples:
                                 >>> a = np.ones((2, 3))
                                 >>> t = mindspore.Tensor.persistent_data_from_numpy(a, 1)
                             )mydelimiter")
    .def("get_bytes", &TensorPy::GetBytes, R"mydelimiter(
                             Get raw data of tensor with type of bytes.

                             Returns:
                                 Bytes of tensor.

                             Examples:
                                 >>> import mindspore as ms
                                 >>> from mindspore import Tensor
                                 >>> x = ms.Tensor([1, 2, 3], ms.int16)
                                 >>> print(x.get_bytes())
                                 b'\x01\x00\x02\x00\x03\x00'
                             )mydelimiter")
    .def("convert_bytes_to_tensor", &TensorPy::ConvertBytesToTensor, R"mydelimiter(
                             Convert raw data to tensor.

                             Returns:
                                 Tensor.

                             Examples:
                                 >>> import mindspore as ms
                                 >>> from mindspore import Tensor
                                 >>> x = Tensor([1, 2, 3], ms.int16)
                                 >>> out = Tensor.convert_bytes_to_tensor(x.get_bytes(), x.shape, x.dtype)
                                 >>> print(x.asnumpy())
                                 [1 2 3]
                             )mydelimiter")
    .def("asnumpy", TensorPy::SyncAsNumpy, R"mydelimiter(
                             Convert tensor to numpy.ndarray.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> array = data.asnumpy()
                                 >>> array
                                 array([[1., 1., 1.],
                                        [1., 1., 1.]])
                             )mydelimiter")
    .def("_flush_from_cache", TensorPy::FlushFromCache, R"mydelimiter(
                             Flush Cache data to Host if tensor is cache enable.

                             Returns:
                                 None.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data._flush_from_cache()
                             )mydelimiter")
    .def("is_persistent_data", &Tensor::is_persistent_data, R"mydelimiter(
                             Check if tensor have persistent data.

                             Returns:
                                 Bool.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.is_persistent_data()
                             )mydelimiter")
    .def("asnumpy_of_slice_persistent_data", TensorPy::AsNumpyOfSlice, R"mydelimiter(
                             Convert tensor to numpy.ndarray of a slice.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2000000000, 256)))
                                 >>> data.asnumpy_of_slice_persistent_data(0, 1)
                             )mydelimiter")
    .def("is_init", &Tensor::is_init, R"mydelimiter(
                             Get tensor init_flag.

                             Returns:
                                 bool, whether the tensor init.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.is_init()
                                 False
                             )mydelimiter")
    .def("set_init_flag", &Tensor::set_init_flag, R"mydelimiter(
                             Set tensor init_flag.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.set_init_flag(True)
                             )mydelimiter")
    .def("dim", &Tensor::DataDim, R"mydelimiter(
                             Get tensor's data dimension.

                             Returns:
                                 int, the dimension of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.dim()
                                 2
                             )mydelimiter")
    .def("assign_value_cpp", &Tensor::AssignValue, R"mydelimiter(
                             Assign another tensor value to this.

                             Arg:
                                 value (:class:`mindspore.tensor`): The value tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                 >>> data2 = mindspore.Tensor(np.ones((2, 2), np.float32))
                                 >>> data.assign_value(data2)
                                 >>> data.shape
                                 (2, 2)
                             )mydelimiter")
    .def("set_dtype", &Tensor::SetDtype, R"mydelimiter(
                              Set the tensor's data type.

                              Arg:
                                  dtype (:class:`mindspore.dtype`): The type of output tensor.

                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> data.set_dtype(mindspore.int32)
                                  mindspore.int32
                              )mydelimiter")
    .def("offload", &Tensor::Offload, R"mydelimiter(
                              Offload tensor data to file.

                              Arg:
                                  str : file path to save tensor data.
                              Returns:
                                  bool, whether the tensor offload success.
                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> data.offload('./test.data')
                                  True
                              )mydelimiter")
    .def("offload_file_path", &Tensor::GetOffloadFilePath, R"mydelimiter(
                              Offload file path for tensor.

                              Returns:
                                 str, offload file path for tensor.
                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> ret = data.offload('./test.data')
                                  >>> ret = (data.offload_file_path() != '')
                                  True
                              )mydelimiter")
    .def("move_to", &TensorPy::MoveTo, py::arg("to"), py::arg("blocking") = nullptr, R"mydelimiter(
                               Copy tensor between host and device asynchronously if blocking=False,
                               otherwise synchronously. if the arg `to`=`CPU`, means D2H copy;
                               if the arg `to`=`GPU` or `to`=`ASCEND`, means H2D copy.

                               Args:
                                   str: A string, "CPU" or "ASCEND" or "GPU".
                                   bool: A bool type value, Default: ``True`` .

                               Returns:
                                      Tensor, with the same type and shape as the "self".

                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> ret = data.move_to("CPU")
                              )mydelimiter")
    .def("_set_user_data", &TensorPy::SetUserData)
    .def("_get_user_data", &TensorPy::GetUserData)
    .def("set_cast_dtype", &Tensor::set_cast_dtype, py::arg("dtype") = nullptr)
    .def("data_sync", &Tensor::data_sync)
    .def("wait_pipeline", &Tensor::ExecuteLazyTask)
    .def("is_contiguous", &Tensor::is_contiguous)
    .def("stride", &Tensor::stride)
    .def("storage_offset", &Tensor::storage_offset)
    .def("register_hook", &pynative::autograd::RegisterHook::RegisterTensorBackwardHook)
    .def("remove_hook", &pynative::autograd::RegisterHook::RemoveTensorBackwardHook)
    .def("__str__", &Tensor::ToString)
    .def("__repr__", &Tensor::ToStringRepr)
    .def("_offload", &TensorPy::Offload)
    .def("set_device_address", &TensorPy::SetDeviceAddress, py::arg("addr"), py::arg("shape"), py::arg("dtype"))
    .def(py::pickle(
      [](const Tensor &t) {  // __getstate__
        /* Return a tuple that fully encodes the state of the object */
        return py::make_tuple(TensorPy::SyncAsNumpy(t));
      },
      [](const py::tuple &t) {  // __setstate__
        if (t.size() != 1) {
          throw std::runtime_error("Invalid state!");
        }
        /* Create a new C++ instance */
        return TensorPy::MakeTensor(t[0].cast<py::array>());
      }));
}

template <typename T>
py::tuple GetSparseTensorShape(const T &sparse_tensor) {
  auto &shape = sparse_tensor.shape();
  py::tuple dims(shape.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = py::int_(shape[i]);
  }
  return dims;
}

py::tuple CSRTensorPy::GetPyTupleShape(const CSRTensor &csr_tensor) { return GetSparseTensorShape(csr_tensor); }

void RegCSRTensor(const py::module *m) {
  // Define python CSRTensor class.
  (void)py::class_<CSRTensor, std::shared_ptr<CSRTensor>>(*m, "CSRTensor")
    .def(py::init(
           [](const BaseTensor &indptr, const BaseTensor &indices, const BaseTensor &values, const py::tuple &shape) {
             return std::make_shared<CSRTensor>(std::make_shared<Tensor>(indptr), std::make_shared<Tensor>(indices),
                                                std::make_shared<Tensor>(values), GetShapeFromTuple(shape));
           }),
         py::arg("indptr"), py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const TensorPythonPtr &indptr, const TensorPythonPtr &indices, const TensorPythonPtr &values,
                     const py::tuple &shape) {
           auto indptrTensor = indptr->GetTensor().get();
           auto indicesTensor = indices->GetTensor().get();
           auto valuesTensor = values->GetTensor().get();
           return std::make_shared<CSRTensor>(std::make_shared<Tensor>(*indptrTensor),
                                              std::make_shared<Tensor>(*indicesTensor),
                                              std::make_shared<Tensor>(*valuesTensor), GetShapeFromTuple(shape));
         }),
         py::arg("indptr"), py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const CSRTensor &csr_tensor) { return std::make_shared<CSRTensor>(csr_tensor); }),
         py::arg("input"))
    .def_property_readonly("_shape", CSRTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &CSRTensor::Dtype)
    .def_property_readonly("_indptr", &CSRTensor::GetIndptr)
    .def_property_readonly("_indices", &CSRTensor::GetIndices)
    .def_property_readonly("_values", &CSRTensor::GetValues)
    .def("__str__", &CSRTensor::ToString)
    .def("__repr__", &CSRTensor::ToString);
}

py::tuple COOTensorPy::GetPyTupleShape(const COOTensor &coo_tensor) { return GetSparseTensorShape(coo_tensor); }

void RegCOOTensor(const py::module *m) {
  // Define python COOTensor class.
  (void)py::class_<COOTensor, std::shared_ptr<COOTensor>>(*m, "COOTensor")
    .def(py::init([](const BaseTensor &indices, const BaseTensor &values, const py::tuple &shape) {
           return std::make_shared<COOTensor>(std::make_shared<Tensor>(indices), std::make_shared<Tensor>(values),
                                              GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const TensorPythonPtr &indices, const TensorPythonPtr &values, const py::tuple &shape) {
           auto indicesTensor = indices->GetTensor().get();
           auto valuesTensor = values->GetTensor().get();
           return std::make_shared<COOTensor>(std::make_shared<Tensor>(*indicesTensor),
                                              std::make_shared<Tensor>(*valuesTensor), GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const COOTensor &coo_tensor) { return std::make_shared<COOTensor>(coo_tensor); }),
         py::arg("input"))
    .def_property_readonly("_shape", COOTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &COOTensor::Dtype)
    .def_property_readonly("_indices", &COOTensor::GetIndices)
    .def_property_readonly("_values", &COOTensor::GetValues)
    .def("__str__", &COOTensor::ToString)
    .def("__repr__", &COOTensor::ToString);
}

py::tuple RowTensorPy::GetPyTupleShape(const RowTensor &row_tensor) { return GetSparseTensorShape(row_tensor); }

void RegRowTensor(const py::module *m) {
  // Define python RowTensor class.
  (void)py::class_<RowTensor, std::shared_ptr<RowTensor>>(*m, "RowTensor")
    .def(py::init([](const BaseTensor &indices, const BaseTensor &values, const py::tuple &shape) {
           return std::make_shared<RowTensor>(std::make_shared<Tensor>(indices), std::make_shared<Tensor>(values),
                                              GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const TensorPythonPtr &indices, const TensorPythonPtr &values, const py::tuple &shape) {
           auto indicesTensor = indices->GetTensor().get();
           auto valuesTensor = values->GetTensor().get();
           return std::make_shared<RowTensor>(std::make_shared<Tensor>(*indicesTensor),
                                              std::make_shared<Tensor>(*valuesTensor), GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const RowTensor &row_tensor) { return std::make_shared<RowTensor>(row_tensor); }),
         py::arg("input"))
    .def_property_readonly("_shape", RowTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &RowTensor::Dtype)
    .def_property_readonly("_indices", &RowTensor::GetIndices)
    .def_property_readonly("_values", &RowTensor::GetValues)
    .def("__str__", &RowTensor::ToString)
    .def("__repr__", &RowTensor::ToString);
}

}  // namespace tensor
}  // namespace mindspore
