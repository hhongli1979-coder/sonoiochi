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
#include <complex>
#include <algorithm>
#include <map>

#include "pybind11/complex.h"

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
#include "utils/ordered_set.h"
#include "pybind_api/ir/tensor_register/tensor_func_reg.h"

namespace mindspore {
namespace pynative::autograd {
struct RegisterHook {
  uint64_t static RegisterTensorBackwardHook(const tensor::Tensor &tensor, const py::function &hook);
  static void RemoveTensorBackwardHook(uint64_t id);
  static py::list GetHooks(const tensor::Tensor &tensor);
};
}  // namespace pynative::autograd
namespace tensor {
namespace {
int checkPyObject(PyObject *obj) {
  if (obj == nullptr) {
    std::cout << "Null PyObject" << std::endl;
    return -1;
  }

  PyObject *type = reinterpret_cast<PyObject *>(mindspore::tensor::getTensorPyType());

  if (!PyObject_IsInstance(obj, type)) {
    Py_DECREF(type);
    return -1;
  }
  Py_DECREF(type);
  PyObject *str_obj = PyObject_Str(obj);
  if (str_obj == nullptr) {
    return -1;
  }
  Py_DECREF(str_obj);
  return 0;
}

#define DEFINE_TENSOR_METHOD_CPYWRAPPER(NAME)                                                          \
  static PyObject *TensorMethod##NAME##_CPyWrapper(PyObject *self, PyObject *args, PyObject *kwargs) { \
    if (checkPyObject(self) == -1) {                                                                   \
      PyErr_SetNone(PyExc_ValueError);                                                                 \
      return NULL;                                                                                     \
    }                                                                                                  \
    py::dict empty_dict;                                                                               \
    py::kwargs py_kwargs(empty_dict);                                                                  \
    if (kwargs != NULL) {                                                                              \
      py_kwargs = py::reinterpret_borrow<py::kwargs>(kwargs);                                          \
    }                                                                                                  \
    py::object py_self = py::reinterpret_borrow<py::object>(self);                                     \
    py::args py_args = py::reinterpret_borrow<py::args>(args);                                         \
    py::object result;                                                                                 \
    try {                                                                                              \
      result = TensorMethod##NAME(py_self, py_args, py_kwargs);                                        \
    } catch (const pybind11::error_already_set &e) {                                                   \
      py::object exc_type = e.type();                                                                  \
      PyErr_SetString(PyExc_RuntimeError, e.what());                                                   \
      if (exc_type.is(py::module::import("builtins").attr("IndexError"))) {                            \
        PyErr_SetString(PyExc_IndexError, e.what());                                                   \
      } else if (exc_type.is(py::module::import("builtins").attr("ValueError"))) {                     \
        PyErr_SetString(PyExc_ValueError, e.what());                                                   \
      } else if (exc_type.is(py::module::import("builtins").attr("TypeError"))) {                      \
        PyErr_SetString(PyExc_TypeError, e.what());                                                    \
      } else {                                                                                         \
        MS_LOG(ERROR) << "wrong pybind11 type.";                                                       \
      }                                                                                                \
    } catch (const std::runtime_error &e) {                                                            \
      std::exception_ptr p = std::current_exception();                                                 \
      if (dynamic_cast<const py::index_error *>(&e)) {                                                 \
        PyErr_SetString(PyExc_IndexError, e.what());                                                   \
      } else if (dynamic_cast<const py::value_error *>(&e)) {                                          \
        PyErr_SetString(PyExc_ValueError, e.what());                                                   \
      } else if (dynamic_cast<const py::type_error *>(&e)) {                                           \
        PyErr_SetString(PyExc_TypeError, e.what());                                                    \
      } else {                                                                                         \
        MS_LOG(ERROR) << "wrong pybind11 runtime_error type.";                                         \
      }                                                                                                \
    }                                                                                                  \
    return result.release().ptr();                                                                     \
  }

#define DEFINE_TENSOR_METHODS_CPYWRAPPERS()         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Abs)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Acos)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Acosh)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Add)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Add_)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Addbmm)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Addmm)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Addmv)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(All)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Allclose)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Any)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Argmax)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Argmin)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Argsort)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Asin)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Asinh)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Atan)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Atan2)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Atanh)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Bincount)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(BitwiseNot)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Ceil)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Chunk)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Clamp)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Clone)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Cos)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Cosh)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Cumsum)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Div)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Div_)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Dot)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Eq)               \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Erf)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Erfc)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Exp)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Exp_)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(ExpandAs)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Expm1)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Fill_)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Flatten)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Floor)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Fmod)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Frac)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Gather)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Gcd)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Greater)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(GreaterEqual)     \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Hardshrink)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Histc)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(IndexSelect)      \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Inverse)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Isclose)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Isfinite)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Isinf)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Isneginf)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Lerp)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Less)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(LessEqual)        \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Log)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Log10)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Log1p)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Log2)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(LogicalAnd)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(LogicalNot)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(LogicalOr)        \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(MaskedFill)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(MaskedFill_)      \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(MaskedSelect)     \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Matmul)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Max)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Maximum)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Mean)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Median)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Min)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Minimum)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Mm)               \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Mul)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Mul_)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(NanToNum)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Nansum)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Narrow)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Neg)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(NewOnes)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(NewZeros)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(NotEqual)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Outer)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Pow)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Prod)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Reciprocal)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Remainder)        \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(RepeatInterleave) \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Reshape)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Round)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Rsqrt)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Scatter)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Scatter_)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(ScatterAdd)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Select)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sigmoid)          \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sin)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sinc)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sinh)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sort)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Split)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sqrt)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Square)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Std)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sub)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sub_)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Subtract)         \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Sum)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(T)                \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Tan)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Tanh)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Tile)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(To)               \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Topk)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Transpose)        \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Tril)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Triu)             \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(TrueDivide)       \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Trunc)            \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(TypeAs)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Unbind)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Unique)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Unsqueeze)        \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Var)              \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(ViewAs)           \
  DEFINE_TENSOR_METHOD_CPYWRAPPER(Where)

DEFINE_TENSOR_METHODS_CPYWRAPPERS()
// PyTypeObject *TensorPyType = getTensorPyType();
PyTypeObject *TensorPyType = getTensorPyType();
struct PyObjDeleter {
  void operator()(PyObject *object) const { Py_DECREF(object); }
};
using PyObjectPtr = std::unique_ptr<PyObject, PyObjDeleter>;
PyObjectPtr SafePtr1(PyObject *object) { return PyObjectPtr(object); }

struct TensorToNumpyRegister {
  TensorToNumpyRegister() { python_adapter::PyAdapterCallback::SetTensorToNumpyHandler(tensor::TensorPybind::AsNumpy); }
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

py::buffer_info TensorPybind::GetPyBufferFromPyArray(const py::array &input) {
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

TensorPtr TensorPybind::MakeTensor(const py::array &input, const TypePtr &type_ptr) {
  py::gil_scoped_acquire acquire;
  // Get input buffer info.
  py::buffer_info buf = TensorPybind::GetPyBufferFromPyArray(input);
  // Check data types.
  auto data_type = type_ptr ? type_ptr->type_id() : TypeId::kTypeUnknown;
  auto buf_type = GetDataType(buf);
  if (buf_type == TypeId::kTypeUnknown && data_type == TypeId::kTypeUnknown) {
    MS_LOG(EXCEPTION) << "Unsupported tensor type!";
  }
  MS_LOG(DEBUG) << "data_type: " << data_type << ", buf_type: " << buf_type;
  if (data_type == TypeId::kObjectTypeString || buf_type == TypeId::kObjectTypeString) {
    return TensorPybind::MakeTensorOfNumpy(input);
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
TensorPtr TensorPybind::MakeTensorOfNumpy(const py::array &input) {
  py::gil_scoped_acquire acquire;
  // Check format.
  if (!IsCContiguous(input)) {
    MS_LOG(EXCEPTION) << "Array should be C contiguous.";
  }
  // Get input buffer info.
  py::buffer_info buf = TensorPybind::GetPyBufferFromPyArray(input);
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
TensorPtr TensorPybind::MakePersistentDataTensorOfNumpy(const py::array &input, const py::int_ slice_num) {
  py::gil_scoped_acquire acquire;
  // Check format.
  if (!IsCContiguous(input)) {
    MS_LOG(EXCEPTION) << "Array should be C contiguous.";
  }
  // Get input buffer info.
  py::buffer_info buf = TensorPybind::GetPyBufferFromPyArray(input);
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

void TensorPybind::SetUserData(const Tensor &tensor, const py::str &key, const py::object &value) {
  const std::string name = key.cast<std::string>();
  const auto &primitive_data = std::make_shared<TensorPyUserData>();
  primitive_data->obj = value;
  const_cast<Tensor &>(tensor).set_user_data<TensorPyUserData>(name, primitive_data);
}

py::object TensorPybind::GetUserData(const Tensor &tensor, const py::str &key) {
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

py::tuple TensorPybind::GetPyTupleShape(const Tensor &tensor) {
  auto &shape = tensor.shape();
  py::tuple dims(shape.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    dims[i] = py::int_(shape[i]);
  }
  return dims;
}

py::tuple TensorPybind::GetPyTupleStrides(const Tensor &tensor) {
  std::vector<ssize_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<ssize_t> strides = GetStrides(shape, tensor.data().itemsize());
  py::tuple py_strides(strides.size());
  for (size_t i = 0; i < strides.size(); ++i) {
    py_strides[i] = py::int_(strides[i]);
  }
  return py_strides;
}

py::int_ TensorPybind::GetPyItemSize(const Tensor &tensor) { return tensor.data().itemsize(); }

py::int_ TensorPybind::GetPyNBytes(const Tensor &tensor) { return tensor.data().nbytes(); }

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

void TensorPybind::FlushFromCache(const Tensor &tensor) {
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

py::bytes TensorPybind::GetBytes(const Tensor &tensor) {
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

TensorPtr TensorPybind::ConvertBytesToTensor(const py::bytes &bytes_obj, const py::tuple &dims,
                                             const TypePtr &type_ptr) {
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

py::object TensorPybind::Item(const Tensor &tensor) {
  auto tensor_element_count = tensor.data().size();
  if (tensor_element_count != 1) {
    MS_EXCEPTION(ValueError) << "The tensor should have only one element, but got " << tensor_element_count << ","
                             << " more than one element is ambiguous.";
  }
  tensor.data_sync();
  auto data_type = tensor.data_type();
  auto data = tensor.data_c();
  switch (data_type) {
    case TypeId::kNumberTypeInt8:
      return py::int_(py::cast(*static_cast<int8_t *>(data)));
    case TypeId::kNumberTypeUInt8:
      return py::int_(py::cast(*static_cast<uint8_t *>(data)));
    case TypeId::kNumberTypeInt16:
      return py::int_(py::cast(*static_cast<int16_t *>(data)));
    case TypeId::kNumberTypeUInt16:
      return py::int_(py::cast(*static_cast<uint16_t *>(data)));
    case TypeId::kNumberTypeInt:
    case TypeId::kNumberTypeInt32:
      return py::int_(py::cast(*static_cast<int *>(data)));
    case TypeId::kNumberTypeUInt32:
      return py::int_(py::cast(*static_cast<uint32_t *>(data)));
    case TypeId::kNumberTypeInt64:
      return py::int_(py::cast(*static_cast<int64_t *>(data)));
    case TypeId::kNumberTypeUInt64:
      return py::int_(py::cast(*static_cast<uint64_t *>(data)));
    case TypeId::kNumberTypeFloat16:
      return py::float_(py::cast(*static_cast<float16 *>(data)));
    case TypeId::kNumberTypeFloat:
    case TypeId::kNumberTypeFloat32:
      return py::float_(py::cast(*static_cast<float *>(data)));
    case TypeId::kNumberTypeDouble:
    case TypeId::kNumberTypeFloat64:
      return py::float_(py::cast(*static_cast<double *>(data)));
    case TypeId::kNumberTypeBFloat16:
      return py::float_(py::cast(*static_cast<bfloat16 *>(data)));
    case TypeId::kNumberTypeBool:
      return py::bool_(py::cast(*static_cast<bool *>(data)));
    case TypeId::kNumberTypeComplex64:
    case TypeId::kNumberTypeComplex:
      return py::cast(std::complex<double>{(*static_cast<float *>(data)), (*(static_cast<float *>(data) + 1))});
    case TypeId::kNumberTypeComplex128:
      return py::cast(std::complex<long double>{(*static_cast<double *>(data)), (*(static_cast<double *>(data) + 1))});
    default:
      MS_EXCEPTION(TypeError) << "Not support tensor data type: " << data_type << ".";
      break;
  }
  return py::none();
}

py::array TensorPybind::SyncAsNumpy(const Tensor &tensor) {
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

py::array TensorPybind::AsNumpy(const Tensor &tensor) {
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

void TensorPybind::Offload(const Tensor &tensor) {
  py::gil_scoped_release gil_release;
  tensor.data_sync();

  // Release device address of graph output tensor.
  const_cast<Tensor &>(tensor).set_device_address(nullptr);
}

void TensorPybind::SetDeviceAddress(const Tensor &tensor, uintptr_t addr, const ShapeVector &shape,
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

uintptr_t TensorPybind::DataPtr(const Tensor &tensor) {
  runtime::Pipeline::Get().WaitForward();
  const auto device_address = tensor.device_address();
  if (device_address == nullptr) {
    MS_LOG(ERROR) << "Tensor device address is null";
    return reinterpret_cast<uintptr_t>(nullptr);
  }
  auto *data_ptr = device_address->GetMutablePtr();
  MS_LOG(DEBUG) << "Get Tensor data ptr " << data_ptr;
  return reinterpret_cast<uintptr_t>(data_ptr);
}

TensorPtr TensorPybind::MoveTo(const Tensor &self, const std::string &to, bool blocking) {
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

py::array TensorPybind::AsNumpyOfSlice(const Tensor &tensor, const int32_t param_key, const int slice_index) {
  py::gil_scoped_acquire acquire;
  py::object owner = py::cast(tensor.data_ptr());
  auto data_numpy = std::dynamic_pointer_cast<PersistentTensorDataNumpy>(tensor.data_ptr());
  MS_EXCEPTION_IF_NULL(data_numpy);

  data_numpy->FillSliceData(param_key, slice_index);

  // Return internal numpy array if tensor data is implemented base on it.
  // And persistent tensor data is only implemented base on numpy array.
  return data_numpy->py_array(owner);
}

py::object TensorPybind::TensorGetItem(const py::object &self, const py::object &py_index) {
  static std::string config_static_shape = common::GetEnv("MS_PYNATIVE_CONFIG_STATIC_SHAPE");
  if (MsContext::GetInstance()->get_param<std::string>(MS_CTX_DEVICE_TARGET) != kAscendDevice ||
      MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE) == kGraphMode || config_static_shape == "1") {
    return self.attr("_getitem_origin")(py_index);
  }
  return self.attr("_getitem")(py_index);
}

py::object TensorPybind::TensorSetItem(const py::object &self, const py::object &py_index, const py::object &py_value) {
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

py::object TensorPyImpl::GetInitializerFromPython(const py::dict &input) {
  if (!input.contains("init") || py::isinstance<py::none>(input["init"])) {
    return py::none();
  }
  return input["init"];
}

bool TensorPyImpl::GetConstArgFromPython(const py::dict &input) {
  if (!input.contains("const_arg") || py::isinstance<py::none>(input["const_arg"])) {
    return false;
  }
  py::object obj = input["const_arg"];
  if (!PyBool_Check(obj.ptr())) {
    MS_EXCEPTION(TypeError) << "For 'Tensor', the type of 'const_arg' should be 'bool', but got type '"
                            << obj.get_type() << "'.";
  }
  return obj.cast<bool>();
}

std::string TensorPyImpl::GetDeviceFromPython(const py::dict &input) {
  if (!input.contains("device") || py::isinstance<py::none>(input["device"])) {
    return "";
  }
  py::object obj = input["device"];
  if (!py::isinstance<py::str>(obj)) {
    MS_EXCEPTION(TypeError) << "For 'Tensor', the device should be string, but got '" << obj.get_type() << "'.";
  }
  std::string device = py::str(obj);
  if (std::strncmp(device.c_str(), "CPU", std::strlen("CPU")) != 0) {
    MS_EXCEPTION(ValueError) << "Only 'CPU' is supported for device, but got '" << device << "'.";
  }
  return device;
}

py::object TensorPyImpl::GetSymbolicShapeFromPython(const py::dict &input) {
  if (!input.contains("symbolic_shape")) {
    return py::none();
  }
  py::object obj = input["symbolic_shape"];
  if (py::isinstance<py::none>(obj) || !py::isinstance<py::list>(obj)) {
    return py::none();
  }
  py::list obj_list = py::cast<py::list>(obj);
  if (obj_list.empty()) {
    return py::none();
  }
  return obj;
}

const TypePtr TensorPyImpl::GetDtypeFromPython(const py::dict &input) {
  if (!input.contains("dtype")) {
    return nullptr;
  }
  py::object obj = input["dtype"];
  if (py::isinstance<py::none>(obj)) {
    return nullptr;
  }
  if (!py::isinstance<Type>(obj)) {
    MS_EXCEPTION(TypeError)
      << "For 'Tensor', the 'dtype' should be one of [mindspore.int8, mindspore.int16, mindspore.int32, "
      << "mindspore.int64, mindspore.uint8, mindspore.uint16, mindspore.uint32, mindspore.uint64, mindspore.float16, "
      << "mindspore.float32, mindspore.float64, mindspore.bfloat16, mindspore.complex64, mindspore.complex128, "
      << "mindspore.int4, mindspore.bool_, mindspore.string_], but got '" << obj.get_type() << "'.";
  }
  return obj.cast<TypePtr>();
}

const ShapeVector TensorPyImpl::GetShapeFromPython(const py::dict &input) {
  ShapeVector shape;
  if (!input.contains("shape") || !py::isinstance<ShapeVector>(input["shape"])) {
    return shape;
  }
  shape = input["shape"].cast<ShapeVector>();
  return shape;
}

TensorPtr TensorPyImpl::InitTensor(const py::dict &input) {
  TypePtr dtype = GetDtypeFromPython(input);
  TensorPtr output = nullptr;
  if (input.contains("input_data") && (!py::isinstance<py::none>(input["input_data"]))) {
    py::object input_obj = input["input_data"];
    if (IsTensorPy(input_obj)) {
      TensorPtr obj = ConvertToTensor(input_obj);
      TypeId data_type = dtype != nullptr ? dtype->type_id() : kTypeUnknown;
      if (data_type == kTypeUnknown || obj->data_type() == data_type) {
        output = std::make_shared<Tensor>(*obj);
      } else {
        output = std::make_shared<Tensor>(*obj, data_type);
      }
    } else if (py::isinstance<py::float_>(input_obj) || py::isinstance<py::int_>(input_obj) ||
               py::isinstance<py::list>(input_obj) || py::isinstance<py::tuple>(input_obj) ||
               PyComplex_CheckExact(input_obj.ptr()) || py::isinstance<py::bytes>(input_obj)) {
      output = TensorPybind::MakeTensor(py::array(input_obj), dtype);
    } else if (py::isinstance<py::array>(input_obj)) {
      output = TensorPybind::MakeTensor(input_obj, dtype);
    }
  } else {
    if (input.contains("shape") &&
        (py::isinstance<py::list>(input["shape"]) || py::isinstance<py::tuple>(input["shape"]))) {
      TypeId data_type = dtype != nullptr ? dtype->type_id() : TypeId::kNumberTypeFloat64;
      output = std::make_shared<Tensor>(data_type, GetShapeFromTuple(input["shape"]));
    } else {
      ShapeVector shape = GetShapeFromPython(input);
      output = std::make_shared<Tensor>(dtype->type_id(), shape);
    }
  }

  MS_EXCEPTION_IF_NULL(output);
  return output;
}

const TensorPyPtr TensorPyImpl::InitTensorPy(const py::dict &input) {
  TensorPtr tensor = InitTensor(input);
  TensorPyPtr tensorpy = std::make_shared<TensorPy>(tensor);
  tensorpy->SetInitializer(GetInitializerFromPython(input));
  tensorpy->SetConstArg(GetConstArgFromPython(input));
  tensorpy->SetDevice(GetDeviceFromPython(input));
  tensorpy->SetSymbolicShape(GetSymbolicShapeFromPython(input));
  tensorpy->SetInitFinished(true);
  return tensorpy;
}

TensorPyPtr TensorPyImpl::MakeTensorOfNumpy(const py::array &input) {
  auto tensor = TensorPybind::MakeTensorOfNumpy(input);
  MS_EXCEPTION_IF_NULL(tensor);
  return std::make_shared<TensorPy>(tensor);
}

TensorPyPtr TensorPyImpl::MakePersistentDataTensorOfNumpy(const py::array &input, const py::int_ slice_num) {
  auto tensor = TensorPybind::MakePersistentDataTensorOfNumpy(input, slice_num);
  MS_EXCEPTION_IF_NULL(tensor);
  return std::make_shared<TensorPy>(tensor);
}

TensorPyPtr TensorPyImpl::ConvertBytesToTensor(const py::bytes &bytes_obj, const py::tuple &dims,
                                               const TypePtr &type_ptr) {
  auto tensor = TensorPybind::ConvertBytesToTensor(bytes_obj, dims, type_ptr);
  MS_EXCEPTION_IF_NULL(tensor);
  return std::make_shared<TensorPy>(tensor);
}

void TensorPyImpl::SetOffload(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  TensorPybind::Offload(*tensor);
}

py::bytes TensorPyImpl::GetBytes(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::GetBytes(*tensor);
}

py::array TensorPyImpl::SyncAsNumpy(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::SyncAsNumpy(*tensor);
}

void TensorPyImpl::FlushFromCache(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::FlushFromCache(*tensor);
}

py::array TensorPyImpl::AsNumpyOfSlice(const TensorPyPtr &tensorpy, const int32_t param_key, int slice_index) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::AsNumpyOfSlice(*tensor, param_key, slice_index);
}

TensorPyPtr TensorPyImpl::MoveTo(const TensorPyPtr &tensorpy, const std::string &to, bool blocking) {
  auto tensor = tensorpy->GetTensor().get();
  auto to_tensor = TensorPybind::MoveTo(*tensor, to, blocking);
  MS_EXCEPTION_IF_NULL(to_tensor);
  return std::make_shared<TensorPy>(to_tensor);
}

void TensorPyImpl::SetDeviceAddress(const TensorPyPtr &tensorpy, uintptr_t addr, const ShapeVector &shape,
                                    const TypePtr type_ptr) {
  auto tensor = tensorpy->GetTensor().get();
  TensorPybind::SetDeviceAddress(*tensor, addr, shape, type_ptr);
}

void TensorPyImpl::SetUserData(const TensorPyPtr &tensorpy, const py::str &key, const py::object &value) {
  auto tensor = tensorpy->GetTensor().get();
  TensorPybind::SetUserData(*tensor, key, value);
}

const py::object TensorPyImpl::GetUserData(const TensorPyPtr &tensorpy, const py::str &key) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::GetUserData(*tensor, key);
}

py::object TensorPyImpl::Item(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::Item(*tensor);
}

uint64_t TensorPyImpl::RegisterTensorBackwardHook(const TensorPyPtr &tensorpy, const py::function &hook) {
  auto tensor = tensorpy->GetTensor().get();
  return pynative::autograd::RegisterHook::RegisterTensorBackwardHook(*tensor, hook);
}

void TensorPyImpl::RemoveTensorBackwardHook(uint64_t handle_id) {
  pynative::autograd::RegisterHook::RemoveTensorBackwardHook(handle_id);
}

py::object TensorPyImpl::GetPythonTensor() {
  static PyObject *tensor_module{nullptr};
  static std::mutex tensor_mutex;

  std::lock_guard<std::mutex> guard(tensor_mutex);
  if (tensor_module == nullptr) {
    tensor_module = PyImport_ImportModule("mindspore.common.tensor");
  }
  return py::reinterpret_borrow<py::object>(tensor_module);
}

py::list TensorPyImpl::GetHooks(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  return pynative::autograd::RegisterHook::GetHooks(*tensor);
}

uintptr_t TensorPyImpl::DataPtr(const TensorPyPtr &tensorpy) {
  auto tensor = tensorpy->GetTensor().get();
  return TensorPybind::DataPtr(*tensor);
}

void RegTensorPyProperty(py::class_<TensorPy, std::shared_ptr<TensorPy>> *tensor_class) {
  tensor_class->def_property_readonly("init_finished", &TensorPy::IsInitFinished);
  tensor_class->def_property("const_arg", &TensorPy::IsConstArg, &TensorPy::SetConstArg);
  tensor_class->def_property("init", &TensorPy::GetInitializer, &TensorPy::SetInitializer);
  tensor_class->def_property("virtual_flag", &TensorPy::IsVirtual, &TensorPy::SetVirtualFlag);
  tensor_class->def_property("device", &TensorPy::GetDevice, &TensorPy::SetDevice);
  tensor_class->def_property("parent_tensor_", &TensorPy::GetParentTensor, &TensorPy::SetParentTensor);
  tensor_class->def_property("index_of_parent_", &TensorPy::GetIndexOfParent, &TensorPy::SetIndexOfParent);
  tensor_class->def_property_readonly("symbolic_shape", &TensorPy::GetSymbolicShape);
  tensor_class->def_property("__ms_parameter_output__", &TensorPy::IsMSParameterOutput,
                             &TensorPy::SetMSParameterOutput);

  tensor_class->def_property_readonly("dtype", &TensorPy::GetDtype, "Get the MetaTensor's dtype.");
  tensor_class->def_property_readonly("shape", &TensorPy::GetShape, "Get the MetaTensor's shape.");
  tensor_class->def_property("param_info", &TensorPy::GetParamInfo, &TensorPy::SetParamInfo);

  tensor_class->def_property("init_flag", &TensorPy::IsInit, &TensorPy::SetInitFlag);
  tensor_class->def_property("adapter_flag", &TensorPy::IsAdapter, &TensorPy::SetAdapterFlag);
  tensor_class->def_property("_dtype", &TensorPy::GetDtype, &TensorPy::SetDtype, R"mydelimiter(
                             Get the tensor's data type.

                             Returns:
                                 type, the data type of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.dtype
                                 Int32
                             )mydelimiter");
  tensor_class->def_property("_shape", &TensorPy::GetPyTupleShape, &TensorPy::SetShape);
  tensor_class->def_property_readonly("_size", &TensorPy::GetDataSize, R"mydelimiter(
                             Get tensor's data size.

                             Returns:
                                 size_t, the size of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.size
                                 6
                             )mydelimiter");
  tensor_class->def_property_readonly("_itemsize", &TensorPy::GetPyItemSize, R"mydelimiter(
                             Get the tensor's length of one element in bytes.

                             Returns:
                                 itemsize, length of one element in bytes.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.itemsize
                                 4
                             )mydelimiter");
  tensor_class->def_property_readonly("_nbytes", &TensorPy::GetPyNBytes, R"mydelimiter(
                             Get the tensor's total number of bytes.

                             Returns:
                                 nbytes, total number of bytes taken by the tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.nbytes
                                 4
                             )mydelimiter");
  tensor_class->def_property_readonly("_strides", &TensorPy::GetPyTupleStrides, R"mydelimiter(
                             Get the tensor's tuple of bytes to step in each dimension
                             when traversing an array.

                             Returns:
                                 tuple[int], the strides of the tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.strides
                                 (4, 4)
                             )mydelimiter");

  tensor_class->def_property("slice_num_of_persistent_data_", &TensorPy::GetSliceNumOfPersistentData,
                             &TensorPy::SetSliceNumOfPersistentData);
  tensor_class->def_property("slice_shape_of_persistent_data_", &TensorPy::GetSliceShapeOfPersistentData,
                             &TensorPy::SetSliceShapeOfPersistentData);
  tensor_class->def_property("_grad", &TensorPy::GetGrad, &TensorPy::SetGrad);
  tensor_class->def_property("_grad_fn", &TensorPy::GetGradFn, &TensorPy::SetGradFn);
  tensor_class->def_property("_requires_grad", &TensorPy::GetRequiresGrad, &TensorPy::SetRequiresGrad);
  tensor_class->def_property("_retain_grad", &TensorPy::GetRetainGrad, &TensorPy::SetRetainGrad);
}

void RegTensorPyFunction(py::class_<TensorPy, std::shared_ptr<TensorPy>> *tensor_class) {
  tensor_class->def("_flatten_tensors", TensorPy::FlattenTensors, py::arg("fusion_size") = 0);
  tensor_class->def("setitem_index_info", TensorIndex::SetItemIndexInfo);
  tensor_class->def("getitem_index_info", TensorIndex::GetItemIndexInfo);
  tensor_class->def("_is_flattened", TensorPy::IsFlattened);
  tensor_class->def("_get_flattened_tensors", TensorPy::GetFlattenedTensors);
  tensor_class->def("_get_fusion_size", TensorPy::GetFusionSize);
  tensor_class->def("_is_test_stub", TensorPy::CheckStub);
  tensor_class->def("from_numpy", TensorPyImpl::MakeTensorOfNumpy, R"mydelimiter(
                             Creates a Tensor from a numpy.ndarray without copy.

                             Arg:
                                 array (numpy.ndarray): The input ndarray.

                             Returns:
                                 Tensor, tensor with shared data to input ndarray.

                             Examples:
                                 >>> a = np.ones((2, 3))
                                 >>> t = mindspore.Tensor.from_numpy(a)
                             )mydelimiter");
  tensor_class->def("persistent_data_from_numpy", TensorPyImpl::MakePersistentDataTensorOfNumpy, R"mydelimiter(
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
                             )mydelimiter");
  tensor_class->def("get_bytes", TensorPyImpl::GetBytes, R"mydelimiter(
                             Get raw data of tensor with type of bytes.

                             Returns:
                                 Bytes of tensor.

                             Examples:
                                 >>> import mindspore as ms
                                 >>> from mindspore import Tensor
                                 >>> x = ms.Tensor([1, 2, 3], ms.int16)
                                 >>> print(x.get_bytes())
                                 b'\x01\x00\x02\x00\x03\x00'
                             )mydelimiter");
  tensor_class->def("convert_bytes_to_tensor", TensorPyImpl::ConvertBytesToTensor, R"mydelimiter(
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
                             )mydelimiter");
  tensor_class->def("asnumpy", TensorPyImpl::SyncAsNumpy, R"mydelimiter(
                             Convert tensor to numpy.ndarray.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> array = data.asnumpy()
                                 >>> array
                                 array([[1., 1., 1.],
                                        [1., 1., 1.]])
                             )mydelimiter");
  tensor_class->def("_flush_from_cache", TensorPyImpl::FlushFromCache, R"mydelimiter(
                             Flush Cache data to Host if tensor is cache enable.

                             Returns:
                                 None.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data._flush_from_cache()
                             )mydelimiter");
  tensor_class->def("is_persistent_data", &TensorPy::IsPersistentData, R"mydelimiter(
                             Check if tensor have persistent data.

                             Returns:
                                 Bool.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.is_persistent_data()
                             )mydelimiter");
  tensor_class->def("asnumpy_of_slice_persistent_data", TensorPyImpl::AsNumpyOfSlice, R"mydelimiter(
                             Convert tensor to numpy.ndarray of a slice.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2000000000, 256)))
                                 >>> data.asnumpy_of_slice_persistent_data(0, 1)
                             )mydelimiter");
  tensor_class->def("is_init", &TensorPy::IsInit, R"mydelimiter(
                             Get tensor init_flag.

                             Returns:
                                 bool, whether the tensor init.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.is_init()
                                 False
                             )mydelimiter");
  tensor_class->def("set_init_flag", &TensorPy::SetInitFlag, R"mydelimiter(
                             Set tensor init_flag.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.set_init_flag(True)
                             )mydelimiter");
  tensor_class->def("dim", &TensorPy::DataDim, R"mydelimiter(
                             Get tensor's data dimension.

                             Returns:
                                 int, the dimension of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.dim()
                                 2
                             )mydelimiter");
  tensor_class->def("assign_value_cpp", &TensorPy::AssignValue, R"mydelimiter(
                             Assign another tensor value to this.

                             Arg:
                                 value (:class:`mindspore.tensor`): The value tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                 >>> data2 = mindspore.Tensor(np.ones((2, 2), np.float32))
                                 >>> data.assign_value(data2)
                                 >>> data.shape
                                 (2, 2)
                             )mydelimiter");
  tensor_class->def("set_dtype", &TensorPy::SetDtype, R"mydelimiter(
                              Set the tensor's data type.

                              Arg:
                                  dtype (:class:`mindspore.dtype`): The type of output tensor.

                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> data.set_dtype(mindspore.int32)
                                  mindspore.int32
                              )mydelimiter");
  tensor_class->def("offload", &TensorPy::Offload, R"mydelimiter(
                              Offload tensor data to file.

                              Arg:
                                  str : file path to save tensor data.
                              Returns:
                                  bool, whether the tensor offload success.
                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> data.offload('./test.data')
                                  True
                              )mydelimiter");
  tensor_class->def("offload_file_path", &TensorPy::GetOffloadFilePath, R"mydelimiter(
                              Offload file path for tensor.

                              Returns:
                                 str, offload file path for tensor.
                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> ret = data.offload('./test.data')
                                  >>> ret = (data.offload_file_path() != '')
                                  True
                              )mydelimiter");
  tensor_class->def("move_to", TensorPyImpl::MoveTo, py::arg("to"), py::arg("blocking") = nullptr, R"mydelimiter(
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
                              )mydelimiter");
  tensor_class->def("_set_user_data", TensorPyImpl::SetUserData);
  tensor_class->def("_get_user_data", TensorPyImpl::GetUserData);
  tensor_class->def("set_cast_dtype", &TensorPy::SetCastDtype, py::arg("dtype") = nullptr);
  tensor_class->def("data_sync", &TensorPy::DataSync);
  tensor_class->def("wait_pipeline", &TensorPy::ExecuteLazyTask);
  tensor_class->def("is_contiguous", &TensorPy::IsContiguous);
  tensor_class->def("stride", &TensorPy::GetStride);
  tensor_class->def("storage_offset", &TensorPy::GetStorageOffset);
  tensor_class->def("register_hook", TensorPyImpl::RegisterTensorBackwardHook);
  tensor_class->def("remove_hook", TensorPyImpl::RemoveTensorBackwardHook);
  tensor_class->def("__str__", &TensorPy::ToString);
  tensor_class->def("__repr__", &TensorPy::ToStringRepr);
  tensor_class->def("_offload", TensorPyImpl::SetOffload);
  tensor_class->def("set_device_address", TensorPyImpl::SetDeviceAddress, py::arg("addr"), py::arg("shape"),
                    py::arg("type_ptr"));
  tensor_class->def("__getitem__", TensorPybind::TensorGetItem);
  tensor_class->def("__setitem__", TensorPybind::TensorSetItem);
  tensor_class->def(py::pickle(
    [](const TensorPyPtr &t) {  // __getstate__
      /* Return a tuple that fully encodes the state of the object */
      return py::make_tuple(TensorPyImpl::SyncAsNumpy(t));
    },
    [](const py::tuple &t) {  // __setstate__
      if (t.size() != 1) {
        throw std::runtime_error("Invalid state!");
      }
      /* Create a new C++ instance */
      py::dict param;
      param["input_data"] = t[0].cast<py::array>();
      return TensorPyImpl::InitTensorPy(param);
    }));
  tensor_class->def("_item", TensorPyImpl::Item, R"mydelimiter(
                            Return the value of this tensor as standard Python number.
                            This only works for tensors with one element.

                            Returns:
                                A scalar, type is defined by the dtype of the Tensor.

                            Examples:
                                # index is None:
                                >>> t = mindspore.Tensor([1])
                                >>> t.item()
                                1
                            )mydelimiter");
  tensor_class->def("_has_auto_grad", &TensorPy::HasAutoGrad);
  tensor_class->def("hooks", TensorPyImpl::GetHooks);
  tensor_class->def("_data_ptr", TensorPyImpl::DataPtr);
  tensor_class->def("_need_contiguous", &TensorPy::NeedContiguous);
}

void RegTensorPy(const py::module *m) {
  auto tensorpyClass = py::class_<TensorPy, std::shared_ptr<TensorPy>>(*m, "TensorPy");
  tensorpyClass.def(py::init([](py::args &va, py::kwargs &kw) {
    struct TensorInitialization {
      PyObject *input_data_;
      PyObject *dtype_;
      PyObject *shape_;
      PyObject *init_;
      PyObject *const_arg_;
      PyObject *device_;
    };
    static const char *kws[] = {"input_data", "dtype", "shape", "init", "const_arg", "device", nullptr};
    constexpr const char fmt[] = "|OOOOOO:Tensor";
    TensorInitialization args = {Py_None, Py_None, Py_None, Py_None, Py_False, Py_None};
    if (!PyArg_ParseTupleAndKeywords(va.ptr(), kw.ptr(), fmt, const_cast<char **>(kws), &args.input_data_, &args.dtype_,
                                     &args.shape_, &args.init_, &args.const_arg_, &args.device_)) {
      MS_EXCEPTION(TypeError) << "Not support tensor input parameter type!!!";
    }
    auto p = TensorPyImpl::GetPythonTensor().attr("_init")(
      py::cast<py::object>(py::handle(args.input_data_)), py::cast<py::object>(py::handle(args.dtype_)),
      py::cast<py::object>(py::handle(args.shape_)), py::cast<py::object>(py::handle(args.init_)),
      py::cast<py::object>(py::handle(args.const_arg_)), py::cast<py::object>(py::handle(args.device_)));
    return TensorPyImpl::InitTensorPy(p);
  }));
  RegTensorPyProperty(&tensorpyClass);
  RegTensorPyFunction(&tensorpyClass);
  RegTensorFunc(&tensorpyClass);
}

// add for tensorpy
static PyObject *TensorPython_get_shape(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::tuple shape_tuple = obj->value.GetPyTupleShape();
  return shape_tuple.release().ptr();  // 将返回值转换为 PyObject*
}

static PyObject *TensorPython_getShape(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  ShapeVector shape_tuple = obj->value.GetShape();
  return py::cast(shape_tuple).release().ptr();  // 将返回值转换为 PyObject*
}

static int TensorPython_set_shape(PyObject *self, PyObject *list_obj, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  std::vector<int64_t> shape;
  if (!PyList_Check(list_obj)) {
    PyErr_SetString(PyExc_TypeError, "Expected a Python list.");
    return -1;
  }

  Py_ssize_t list_size = PyList_Size(list_obj);
  for (Py_ssize_t i = 0; i < list_size; ++i) {
    PyObject *item = PyList_GetItem(list_obj, i);
    if (!PyLong_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "List items must be integers.");
      shape.clear();
      return -1;
    }
    int64_t value = PyLong_AsLongLong(item);
    if (value == -1 && PyErr_Occurred()) {
      shape.clear();
      return -1;
    }
    shape.push_back(value);
  }

  obj->value.GetBaseTensor()->set_shape(shape);
  return 0;
}

// setter
static PyObject *TensorPython_get_InitFinish(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return PyBool_FromLong(obj->value.IsInitFinished() ? 1 : 0);
}

static PyObject *TensorPython_get_ConstArg(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return py::bool_(obj->value.IsConstArg()).release().ptr();
}

static PyObject *TensorPython_get_init(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object init_obj = obj->value.GetInitializer();
  return init_obj.release().ptr();
}

static PyObject *TensorPython_get_device(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  std::string deviceString = obj->value.GetDevice();
  return PyUnicode_FromString(deviceString.c_str());
}

static PyObject *TensorPython_get_ParentTensor(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object parentTensor_obj = obj->value.GetParentTensor();
  return parentTensor_obj.release().ptr();
}

static PyObject *TensorPython_get_IndexOfParent(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object indexOfParent_obj = obj->value.GetIndexOfParent();
  return indexOfParent_obj.release().ptr();
}

static PyObject *TensorPython_get_init_flag(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return PyBool_FromLong(obj->value.GetTensor()->is_init() ? 1 : 0);
}

static PyObject *TensorPython_get_adapter_flag(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return PyBool_FromLong(obj->value.GetTensor()->is_adapter() ? 1 : 0);
}

static PyObject *TensorPython_get_dtype(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  TypePtr type_ptr = obj->value.GetBaseTensor()->Dtype();
  return py::cast(type_ptr).release().ptr();
}

static PyObject *TensorPython_get_size(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  size_t size = obj->value.GetBaseTensor()->DataSize();
  return PyLong_FromSize_t(size);
}

static PyObject *TensorPython_get_itemsize(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  size_t itemsize = obj->value.GetBaseTensor()->data().itemsize();
  return PyLong_FromSize_t(itemsize);
}

static PyObject *TensorPython_get_nbytes(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  size_t nbytes = obj->value.GetBaseTensor()->data().nbytes();  // 调用 data().nbytes()
  return PyLong_FromSize_t(nbytes);
}

static PyObject *TensorPython_get_strides(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto py_strides = TensorPybind::GetPyTupleStrides(*(obj->value.GetTensor()));  // 获取 strides
  return py_strides.release().ptr();                                             // 释放给 Python
}

static PyObject *TensorPython_get_paramInfo(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);

  return py::cast(obj->value.GetParamInfo()).release().ptr();
}

static PyObject *TensorPython_get_Virtual(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  return py::bool_(obj->value.IsVirtual()).release().ptr();
}

static PyObject *TensorPython_get_SymbolicShape(PyObject *self, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object symbolicShape = obj->value.GetSymbolicShape();
  return symbolicShape.release().ptr();
}

static int TensorPython_set_ConstArg(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The init_flag property value must be a boolean.");
    return -1;
  }
  obj->value.SetConstArg(value == Py_True);
  return 0;
}

static int TensorPython_set_init(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  py::object initializer_object = py::reinterpret_borrow<py::object>(value);
  Py_INCREF(value);
  obj->value.SetInitializer(initializer_object);
  return 0;
}

static int TensorPython_set_device(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  const char *deviceString = PyUnicode_AsUTF8(value);
  obj->value.SetDevice(std::string(deviceString));
  return 0;
}

static int TensorPython_set_ParentTensor(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  Py_INCREF(value);
  obj->value.SetParentTensor(py::reinterpret_borrow<py::object>(value));
  return 0;
}

static int TensorPython_set_IndexOfParent(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  Py_INCREF(value);
  obj->value.SetIndexOfParent(py::reinterpret_borrow<py::object>(value));
  return 0;
}

static int TensorPython_set_init_flag(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The init_flag property value must be a boolean.");
    return -1;
  }
  obj->value.GetTensor()->set_init_flag(value == Py_True);
  return 0;
}

static int TensorPython_set_adapter_flag(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The adapter_flag property value must be a boolean.");
    return -1;
  }
  obj->value.GetTensor()->set_adapter_flag(value == Py_True);
  return 0;
}

static int TensorPython_set_paramInfo(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);

  // 将 value 强制转换为 ParamInfoPtr
  ParamInfoPtr paramInfo_object = py::cast<ParamInfoPtr>(value);
  obj->value.SetParamInfo(paramInfo_object);
  return 0;
}

static int TensorPython_set_dtypeObj(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);

  // 将 value 强制转换为 ParamInfoPtr
  TypePtr dtype_object = py::cast<TypePtr>(value);
  obj->value.SetDtype(dtype_object);
  return 0;
}

static int TensorPython_set_VirtualFlag(PyObject *self, PyObject *value, void *) {
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  if (!PyBool_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "The init_flag property value must be a boolean.");
    return -1;
  }
  obj->value.SetVirtualFlag(value == Py_True);
  return 0;
}

static PyGetSetDef PyTensorPython_getseters[] = {
  {"param_info", (getter)TensorPython_get_paramInfo, (setter)TensorPython_set_paramInfo, "paramInfo of the tensor",
   nullptr},
  {"init_finished", (getter)TensorPython_get_InitFinish, nullptr,
   "Indicates whether the Tensor initialization is finished.", NULL},
  {"const_arg", (getter)TensorPython_get_ConstArg, (setter)TensorPython_set_ConstArg,
   "Whether the tensor is a constant when it is used for the argument of a network.", NULL},
  {"init", (getter)TensorPython_get_init, (setter)TensorPython_set_init, "The information of init data.", NULL},
  {"device", (getter)TensorPython_get_device, (setter)TensorPython_set_device,
   "This parameter is reserved and does not need to be configured.", NULL},
  {"parent_tensor_", (getter)TensorPython_get_ParentTensor, (setter)TensorPython_set_ParentTensor,
   "If current Tensor is an index value of another Tensor, set to another Tensor.", NULL},
  {"index_of_parent_", (getter)TensorPython_get_IndexOfParent, (setter)TensorPython_set_IndexOfParent,
   "index_of_parent_ will set to the index.", NULL},
  {"adapter_flag", (getter)TensorPython_get_adapter_flag, (setter)TensorPython_set_adapter_flag, "Get the adapter flag",
   NULL},
  {"init_flag", (getter)TensorPython_get_init_flag, (setter)TensorPython_set_init_flag, "Get the initialization flag",
   NULL},
  {"_dtype", (getter)TensorPython_get_dtype, (setter)TensorPython_set_dtypeObj, R"mydelimiter(
                             Get the tensor's data type.

                             Returns:
                                 type, the data type of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.dtype
                                 Int32
                             )mydelimiter",
   NULL},
  {"dtype", (getter)TensorPython_get_dtype, nullptr, "Get the MetaTensor's dtype.", NULL},
  {"_shape", (getter)TensorPython_get_shape, (setter)TensorPython_set_shape, "Shape of the tensor", NULL},
  {"shape", (getter)TensorPython_getShape, nullptr, "Get the MetaTensor's shape.", NULL},
  {"_size", (getter)TensorPython_get_size, nullptr, R"mydelimiter(
                             Get tensor's data size.

                             Returns:
                                 size_t, the size of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.size
                                 6
                             )mydelimiter",
   nullptr},
  {"_itemsize", (getter)TensorPython_get_itemsize, nullptr, R"mydelimiter(
                             Get the tensor's length of one element in bytes.

                             Returns:
                                 itemsize, length of one element in bytes.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.itemsize
                                 4
                             )mydelimiter",
   nullptr},
  {"_nbytes", (getter)TensorPython_get_nbytes, nullptr, R"mydelimiter(
                             Get the tensor's total number of bytes.

                             Returns:
                                 nbytes, total number of bytes taken by the tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.nbytes
                                 4
                             )mydelimiter",
   nullptr},
  {"_strides", (getter)TensorPython_get_strides, nullptr, R"mydelimiter(
                             Get the tensor's tuple of bytes to step in each dimension
                             when traversing an array.

                             Returns:
                                 tuple[int], the strides of the tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 1), np.int32))
                                 >>> data.strides
                                 (4, 4)
                             )mydelimiter",
   nullptr},
  {"virtual_flag", (getter)TensorPython_get_Virtual, (setter)TensorPython_set_VirtualFlag, "Get the _virtual flag.",
   NULL},
  {"symbolic_shape", (getter)TensorPython_get_SymbolicShape, nullptr, "Get the symbolic shape.", NULL},
  {NULL}  // Sentinel
};

PyObject *TensorPy_pynew(PyTypeObject *type, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *self;

  // 分配内存
  self = (PyType<TensorPy> *)type->tp_alloc(type, 0);
  if (self != nullptr) {
    // self->tensor = nullptr; // 初始化智能指针为 nullptr
  }
  return reinterpret_cast<PyObject *>(self);
}

static int TensorPy_pyinit(PyObject *obj, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *self = reinterpret_cast<PyType<TensorPy> *>(obj);
  // parameter 场景拦截
  if (self->value.IsInitFinished()) {
    return 0;
  }
  struct TensorInitialization {
    PyObject *input_data_;
    PyObject *dtype_;
    PyObject *shape_;
    PyObject *init_;
    PyObject *const_arg_;
    PyObject *device_;
  };
  static const char *kws[] = {"input_data", "dtype", "shape", "init", "const_arg", "device", nullptr};
  constexpr const char fmt[] = "|OOOOOO:Tensor";
  TensorInitialization argsT = {Py_None, Py_None, Py_None, Py_None, Py_False, Py_None};
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, fmt, const_cast<char **>(kws), &argsT.input_data_, &argsT.dtype_,
                                   &argsT.shape_, &argsT.init_, &argsT.const_arg_, &argsT.device_)) {
    MS_EXCEPTION(TypeError) << "Not support tensor input parameter type!!!";
  }
  try {
    auto p = TensorPyImpl::GetPythonTensor().attr("_init")(
      py::cast<py::object>(py::handle(argsT.input_data_)), py::cast<py::object>(py::handle(argsT.dtype_)),
      py::cast<py::object>(py::handle(argsT.shape_)), py::cast<py::object>(py::handle(argsT.init_)),
      py::cast<py::object>(py::handle(argsT.const_arg_)), py::cast<py::object>(py::handle(argsT.device_)));
    TensorPtr tensor = TensorPyImpl::InitTensor(p);
    new (&self->value) TensorPy(tensor);
    self->value.SetInitializer(TensorPyImpl::GetInitializerFromPython(p));
    self->value.SetConstArg(TensorPyImpl::GetConstArgFromPython(p));
    self->value.SetDevice(TensorPyImpl::GetDeviceFromPython(p));
    self->value.SetSymbolicShape(TensorPyImpl::GetSymbolicShapeFromPython(p));
    self->value.SetInitFinished(true);
  } catch (const std::exception &e) {
    // 捕获 C++ 异常并在 Python 层抛出
    PyErr_SetString(PyExc_TypeError, e.what());

    // 此时必须返回 NULL 来告知 Python 发生了错误
    return -1;
  }

  return 0;
}

static PyObject *TensorPython_set_paramInfo_(PyObject *, PyObject *args) {
  PyObject *self;
  PyObject *value;
  // 解析参数
  if (!PyArg_ParseTuple(args, "OO", &self, &value)) {
    return nullptr;
  }
  // 将 self 转换为 TensorPy 对象
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  Py_INCREF(value);
  // 将 value 强制转换为 ParamInfoPtr
  ParamInfoPtr paramInfo_object = py::cast<ParamInfoPtr>(value);
  obj->value.SetParamInfo(paramInfo_object);
  Py_RETURN_NONE;
}

static PyObject *TensorPython_asnumpy(PyObject *self, PyObject *args) {
  PyType<TensorPy> *py_tensor;
  pybind11::array np_array;
  if (self == NULL) {
    PyObject *oriTensor;
    if (!PyArg_ParseTuple(args, "O", &oriTensor)) {
      return nullptr;
    }
    py_tensor = (PyType<TensorPy> *)oriTensor;
    TensorPy &tensorPy = py_tensor->value;
    // 调用 TensorPy 的 SyncAsNumpy 方法,返回 pybind11::array
    auto tensor = tensorPy.GetTensor().get();
    try {
      np_array = TensorPybind::SyncAsNumpy(*tensor);  // 假设 SyncAsNumpy 返回 pybind11::array
    } catch (const pybind11::error_already_set &e) {
      py::object exc_type = e.type();
      // 捕获 C++ 异常并在 Python 层抛出
      PyErr_SetString(PyExc_RuntimeError, e.what());
      if (exc_type.is(py::module::import("builtins").attr("IndexError"))) {
        PyErr_SetString(PyExc_IndexError, e.what());
      } else if (exc_type.is(py::module::import("builtins").attr("ValueError"))) {
        PyErr_SetString(PyExc_ValueError, e.what());
      } else if (exc_type.is(py::module::import("builtins").attr("TypeError"))) {
        PyErr_SetString(PyExc_TypeError, e.what());
      } else {
        MS_LOG(ERROR) << "wrong pybind11 type.";
      }
    } catch (const std::runtime_error &e) {
      std::exception_ptr p = std::current_exception();
      if (dynamic_cast<const py::index_error *>(&e)) {
        PyErr_SetString(PyExc_IndexError, e.what());
      } else if (dynamic_cast<const py::value_error *>(&e)) {
        PyErr_SetString(PyExc_ValueError, e.what());
      } else if (dynamic_cast<const py::type_error *>(&e)) {
        PyErr_SetString(PyExc_TypeError, e.what());
      } else {
        MS_LOG(ERROR) << "wrong pybind11 runtime_error type.";
      }
    }
    return np_array.release().ptr();  // 使用 ptr() 获取 PyObject* 指针
  }
  // 将 PyObject* 转换为 PyType<TensorPy>*
  py_tensor = (PyType<TensorPy> *)self;
  TensorPy &tensorPy = py_tensor->value;
  // 调用 TensorPy 的 SyncAsNumpy 方法,返回 pybind11::array
  auto tensor = tensorPy.GetTensor().get();
  np_array = TensorPybind::SyncAsNumpy(*tensor);  // 假设 SyncAsNumpy 返回 pybind11::array
  // 使用 ptr() 获取底层 PyObject* 指针并返回

  return np_array.release().ptr();  // 使用 ptr() 获取 PyObject* 指针
}

static PyObject *TensorPython_data_sync(PyObject *self, PyObject *args) {
  // 将 self 转换为 PyType<TensorPy>*
  PyType<TensorPy> *py_tensor;
  bool need_wait;
  if (self != NULL) {
    py_tensor = (PyType<TensorPy> *)self;

    // 获取 C++ 对象
    TensorPy &tensor = py_tensor->value;

    if (!PyArg_ParseTuple(args, "p", &need_wait)) {  // "p" 代表解析布尔类型
      return NULL;
    }

    // 调用 C++ 中的 DataSync 方法
    tensor.DataSync(need_wait);
  } else {
    PyObject *oriTensor;
    if (!PyArg_ParseTuple(args, "Op", &oriTensor, &need_wait)) {  // "p" 代表解析布尔类型
      return NULL;
    }
    py_tensor = (PyType<TensorPy> *)oriTensor;
    TensorPy &tensor = py_tensor->value;
    // 调用 C++ 中的 DataSync 方法
    tensor.DataSync(need_wait);
  }
  // 返回 None,表示无返回值
  Py_RETURN_NONE;
}

static PyObject *TensorPython_repr(PyObject *self, PyObject *args) {
  // 将 PyObject* 转换为 PyType<TensorPy>*
  PyType<TensorPy> *py_tensor = (PyType<TensorPy> *)self;

  // 获取字符串表示
  std::string repr = py_tensor->value.ToStringRepr();

  // 返回 Python 字符串
  return PyUnicode_FromString(repr.c_str());
}

static PyObject *TensorPython_from_numpy(PyObject *self, PyObject *args) {
  PyObject *numpy_array;
  // 解析参数
  if (!PyArg_ParseTuple(args, "O", &numpy_array)) {
    return nullptr;
  }

  // 检查是否为 NumPy 数组
  if (!py::isinstance<py::array>(numpy_array)) {
    PyErr_SetString(PyExc_TypeError, "Expected a NumPy array.");
    return nullptr;
  }

  // 转换 PyObject* 为 pybind11::array
  py::array input = py::cast<py::array>(numpy_array);

  // 调用 TensorPy::MakeTensorOfNumpy
  TensorPyPtr tensor = TensorPyImpl::MakeTensorOfNumpy(input);
  // 创建一个新的 PyType<TensorPy> 对象
  PyType<TensorPy> *result = (PyType<TensorPy> *)TensorPyType->tp_alloc(TensorPyType, 0);
  if (result == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to create TensorPy object");
    return nullptr;
  }

  // 将 shared_ptr 中的对象解引用并赋值给 result->value
  new (&result->value) TensorPy(tensor);
  // 返回封装好的 PyObject*
  return reinterpret_cast<PyObject *>(result);
}

static PyObject *TensorIndex_setitem_index_info(PyObject *self, PyObject *args) {
  PyObject *py_data;
  PyObject *py_index;
  PyObject *py_value;
  int is_ascend = 1;

  // 解析参数
  if (!PyArg_ParseTuple(args, "OOO|i", &py_data, &py_index, &py_value, &is_ascend)) {
    return nullptr;
  }
  // 将 PyObject* 转换为 pybind11::object
  pybind11::object data = pybind11::reinterpret_borrow<pybind11::object>(py_data);
  pybind11::object index = pybind11::reinterpret_borrow<pybind11::object>(py_index);
  pybind11::object value = pybind11::reinterpret_borrow<pybind11::object>(py_value);
  pybind11::bool_ ascend = static_cast<bool>(is_ascend);
  py::object result;
  try {
    // 调用 TensorIndex 的 SetItemIndexInfo 方法

    result = TensorIndex::SetItemIndexInfo(data, index, value, ascend);

  } catch (const pybind11::error_already_set &e) {
    // 捕获 C++ 异常并在 Python 层抛出
    PyErr_SetString(PyExc_IndexError, e.what());

    // 此时必须返回 NULL 来告知 Python 发生了错误
    return NULL;
  }

  return result.release().ptr();
}

static PyObject *TensorIndex_getitem_index_info(PyObject *self, PyObject *args) {
  PyObject *py_data;
  PyObject *py_index;
  int is_ascend = 1;
  if (!PyArg_ParseTuple(args, "OO|i", &py_data, &py_index, &is_ascend)) {
    return nullptr;
  }
  py::object data = py::reinterpret_borrow<py::object>(py_data);
  py::object index = py::reinterpret_borrow<py::object>(py_index);
  py::bool_ ascend = static_cast<bool>(is_ascend);
  py::object result;

  try {
    result = TensorIndex::GetItemIndexInfo(data, index, ascend);
  } catch (const pybind11::error_already_set &e) {
    // 捕获 C++ 异常并在 Python 层抛出
    PyErr_SetString(PyExc_IndexError, e.what());

    // 此时必须返回 NULL 来告知 Python 发生了错误
    return NULL;
  }

  // 新增的判断：如果 result 为空,则返回 Py_None
  if (result.is_none()) {
    Py_INCREF(Py_None);
    return Py_None;
  }

  return result.release().ptr();
}

static PyObject *TensorIndex_is_flattened(PyObject *self, PyObject *args) {
  PyObject *tensor_list;
  if (!PyArg_ParseTuple(args, "O", &tensor_list)) {
    PyErr_SetString(PyExc_TypeError, "Expected a list of TensorPy objects.");
    return NULL;
  }

  if (!PyList_Check(tensor_list)) {
    PyErr_SetString(PyExc_TypeError, "Argument must be a list.");
    return NULL;
  }
  TensorPtrList tensors;
  for (Py_ssize_t i = 0; i < PyList_Size(tensor_list); i++) {
    PyObject *item = PyList_GetItem(tensor_list, i);
    Py_INCREF(item);
    PyType<TensorPy> *tensor_py_type = reinterpret_cast<PyType<TensorPy> *>(item);
    tensors.emplace_back(tensor_py_type->value.GetTensor());
  }

  bool result = Tensor::IsFlattened(tensors);

  if (result) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
}

static PyObject *TensorPython_check_stub(PyObject *self, PyObject *args) {
  bool result = Tensor::CheckStub();
  return PyBool_FromLong(result);
}

static PyObject *TensorPy_make_persistent_data_tensor(PyObject *self, PyObject *args) {
  PyObject *py_input;
  PyObject *py_slice_num;
  if (!PyArg_ParseTuple(args, "OO", &py_input, &py_slice_num)) {
    return nullptr;
  }
  py::array input = py::reinterpret_borrow<py::array>(py_input);
  py::int_ slice_num = py::reinterpret_borrow<py::int_>(py_slice_num);
  TensorPtr tensor = TensorPybind::MakePersistentDataTensorOfNumpy(input, slice_num);
  PyType<TensorPy> *result = (PyType<TensorPy> *)TensorPyType->tp_alloc(TensorPyType, 0);
  if (result == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to create TensorPy object");
    return nullptr;
  }

  // 将 shared_ptr 中的对象解引用并赋值给 result->value
  new (&result->value) TensorPy(tensor);
  // 返回封装好的 PyObject*
  return reinterpret_cast<PyObject *>(result);
}

static PyObject *TensorPython_get_bytes(PyObject *self, PyObject *args) {
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto tensor = obj->value.GetTensor().get();
  py::bytes bytes = TensorPybind::GetBytes(*tensor);
  return bytes.release().ptr();
}

static PyObject *TensorPy_convert_bytes_to_tensor(PyObject *self, PyObject *args) {
  PyObject *bytes_obj;     // py::bytes 对象
  PyObject *dims_obj;      // py::tuple 对象
  PyObject *type_ptr_obj;  // TypePtr 对象
  if (!PyArg_ParseTuple(args, "OOO", &bytes_obj, &dims_obj, &type_ptr_obj)) {
    return nullptr;
  }
  py::bytes bytes = py::reinterpret_borrow<py::bytes>(bytes_obj);
  py::tuple dims = py::reinterpret_borrow<py::tuple>(dims_obj);
  TypePtr type_ptr = py::cast<TypePtr>(py::handle(type_ptr_obj));
  TensorPyPtr tensor = TensorPyImpl::ConvertBytesToTensor(bytes, dims, type_ptr);
  PyType<TensorPy> *py_tensor = (PyType<TensorPy> *)TensorPyType->tp_alloc(TensorPyType, 0);
  if (py_tensor == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to create TensorPy object");
    return nullptr;
  }
  new (&py_tensor->value) TensorPy(tensor);
  return reinterpret_cast<PyObject *>(py_tensor);
}

static PyObject *TensorPython_flush_from_cache(PyObject *self, PyObject *args) {
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  auto tensor = obj->value.GetTensor().get();
  TensorPybind::FlushFromCache(*tensor);
  Py_RETURN_NONE;
}

static PyObject *TensorPython_is_persistent_data(PyObject *self, PyObject *args) {
  PyType<TensorPy> *obj = reinterpret_cast<PyType<TensorPy> *>(self);
  bool result = obj->value.IsPersistentData();
  return PyBool_FromLong(result);
}

static PyObject *TensorPython_asnumpy_of_slice_persistent_data(PyObject *self, PyObject *args) {
  int32_t param_key;
  int slice_index;
  if (!PyArg_ParseTuple(args, "ii", &param_key, &slice_index)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  auto tensorTmp = tensor->value.GetTensor().get();
  py::array np_array = TensorPybind::AsNumpyOfSlice(*tensorTmp, param_key, slice_index);
  return np_array.release().ptr();
}

static PyObject *TensorPython_is_init(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  bool result = tensor->value.IsInit();
  return PyBool_FromLong(result);
}

static PyObject *TensorPython_set_initFlag(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  int flag;
  if (!PyArg_ParseTuple(args, "i", &flag)) {
    return nullptr;
  }
  tensor->value.SetInitFlag(static_cast<bool>(flag));
  Py_RETURN_NONE;
}

static PyObject *TensorPython_data_dim(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  int dim = tensor->value.DataDim();
  return PyLong_FromLong(dim);
}

static PyObject *TensorPython_assign_value(PyObject *self, PyObject *args) {
  PyObject *py_tensor;
  if (!PyArg_ParseTuple(args, "O", &py_tensor)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  if (PyObject_TypeCheck(py_tensor, TensorPyType)) {
    PyType<TensorPy> *tensorpy = (PyType<TensorPy> *)(py_tensor);
    tensor->value.AssignValue(tensorpy->value);
  } else if (py::isinstance<mindspore::tensor::BaseTensor>(py_tensor) || py::isinstance<Tensor>(py_tensor)) {
    Tensor *tensor_data = reinterpret_cast<Tensor *>(py_tensor);
    tensor->value.GetTensor()->AssignValue(*tensor_data);
  } else {
    PyType<TensorPy> *tensorpy = (PyType<TensorPy> *)(py_tensor);
    tensor->value.AssignValue(tensorpy->value);
  }
  Py_INCREF(self);
  return self;
}

static PyObject *TensorPython_set_dtype(PyObject *self, PyObject *args) {
  PyObject *py_type;

  if (!PyArg_ParseTuple(args, "O", &py_type)) {
    return nullptr;
  }
  TypePtr type_ptr = py::cast<TypePtr>(py::handle(py_type));
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  TypePtr result = tensor->value.SetDtype(type_ptr);

  return py::cast(result).release().ptr();
}

static PyObject *TensorPython_offload(PyObject *self, PyObject *args) {
  const char *file_path;
  if (!PyArg_ParseTuple(args, "s", &file_path)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool success = tensor->value.Offload(file_path);
  return PyBool_FromLong(success);
}

static PyObject *TensorPython_get_offload_file_path(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  const std::string &file_path = tensor->value.GetOffloadFilePath();
  return PyUnicode_FromString(file_path.c_str());
}

static PyObject *TensorPython_move_to(PyObject *self, PyObject *args) {
  const char *to;
  int blocking;
  if (!PyArg_ParseTuple(args, "si", &to, &blocking)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor().get();
  TensorPtr result = TensorPybind::MoveTo(*tensorTmp, std::string(to), blocking);
  return py::cast(result).release().ptr();
}

static PyObject *TensorPy_set_user_data(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  const char *key;
  PyObject *value_obj;
  if (!PyArg_ParseTuple(args, "sO", &key, &value_obj)) {
    return nullptr;
  }
  Py_INCREF(value_obj);
  TensorPybind::SetUserData(*(tensor->value.GetTensor().get()), py::str(key),
                            py::reinterpret_borrow<py::object>(value_obj));
  Py_RETURN_NONE;
}

static PyObject *TensorPy_get_user_data(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  const char *key;
  if (!PyArg_ParseTuple(args, "s", &key)) {
    return nullptr;
  }
  py::object result = TensorPybind::GetUserData(*(tensor->value.GetTensor().get()), py::str(key));
  return result.release().ptr();
}

static PyObject *TensorPython_set_cast_dtype(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyObject *dtype_obj = nullptr;
  if (!PyArg_ParseTuple(args, "|O", &dtype_obj)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  TypePtr dtype = nullptr;
  if (dtype_obj != nullptr) {
    dtype = py::cast<TypePtr>(py::handle(dtype_obj));
  }
  tensor->value.SetCastDtype(dtype);
  Py_RETURN_NONE;
}

static PyObject *TensorPython_execute_lazy_task(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = reinterpret_cast<PyType<TensorPy> *>(self);
  tensor->value.ExecuteLazyTask();
  Py_RETURN_NONE;
}

static PyObject *TensorPython_is_contiguous(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.IsContiguous();
  return PyBool_FromLong(result);
}

static PyObject *TensorPython_get_stride(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  std::vector<int64_t> stride = tensor->value.GetStride();
  PyObject *py_stride = PyList_New(stride.size());
  for (size_t i = 0; i < stride.size(); ++i) {
    PyList_SetItem(py_stride, i, PyLong_FromLongLong(stride[i]));
  }

  return py_stride;
}

static PyObject *TensorPython_get_storage_offset(PyObject *self, PyObject *args) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  int64_t offset = tensor->value.GetStorageOffset();
  return PyLong_FromLongLong(offset);
}

static PyObject *RegisterTensorBackwardHook(PyObject *self, PyObject *args) {
  PyObject *tensor_obj;
  PyObject *hook_func;
  if (!PyArg_ParseTuple(args, "OO", &tensor_obj, &hook_func)) {
    return nullptr;
  }
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)tensor_obj;
  py::function hook = py::cast<py::function>(hook_func);
  uint64_t hook_id =
    pynative::autograd::RegisterHook::RegisterTensorBackwardHook(*(tensor->value.GetTensor().get()), hook);
  return PyLong_FromUnsignedLongLong(hook_id);
}

static PyObject *RemoveTensorBackwardHook(PyObject *self, PyObject *args) {
  uint64_t handle_id;
  if (!PyArg_ParseTuple(args, "K", &handle_id)) {
    return nullptr;
  }
  pynative::autograd::RegisterHook::RemoveTensorBackwardHook(handle_id);
  Py_RETURN_NONE;
}

static PyObject *TensorPython_ToString(PyObject *self, PyObject *) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  std::string result = tensor->value.ToString();
  return PyUnicode_FromString(result.c_str());
}

static PyObject *TensorPython_SetOffload(PyObject *self, PyObject *) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor().get();
  TensorPybind::Offload(*tensorTmp);

  Py_RETURN_NONE;
}

static PyObject *TensorPython_set_device_address(PyObject *self, PyObject *args) {
  uintptr_t addr;
  PyObject *shape_obj;
  PyObject *type_ptr_obj;

  if (!PyArg_ParseTuple(args, "kO!O!", &addr, &PyList_Type, &shape_obj, &PyCapsule_Type, &type_ptr_obj)) {
    return nullptr;
  }
  ShapeVector shape;
  for (Py_ssize_t i = 0; i < PyList_Size(shape_obj); ++i) {
    PyObject *item = PyList_GetItem(shape_obj, i);
    shape.push_back(PyLong_AsLong(item));
  }
  TypePtr type_ptr = py::cast<TypePtr>(py::handle(type_ptr_obj));
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor().get();
  TensorPybind::SetDeviceAddress(*tensorTmp, addr, shape, type_ptr);

  Py_RETURN_NONE;
}

static PyObject *TensorPython_GetItem(PyObject *self, PyObject *args) {
  PyObject *py_index = NULL;
  if (!PyArg_ParseTuple(args, "O", &py_index)) {
    return NULL;
  }
  py::object result;
  try {
    result = TensorPybind::TensorGetItem(py::reinterpret_borrow<py::object>(self),
                                         py::reinterpret_borrow<py::object>(py_index));
  } catch (const pybind11::error_already_set &e) {
    py::object exc_type = e.type();
    PyErr_SetString(PyExc_RuntimeError, e.what());
    if (exc_type.is(py::module::import("builtins").attr("IndexError"))) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (exc_type.is(py::module::import("builtins").attr("ValueError"))) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (exc_type.is(py::module::import("builtins").attr("TypeError"))) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      MS_LOG(ERROR) << "wrong pybind11 type.";
    }
  } catch (const std::runtime_error &e) {
    std::exception_ptr p = std::current_exception();
    if (dynamic_cast<const py::index_error *>(&e)) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (dynamic_cast<const py::value_error *>(&e)) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (dynamic_cast<const py::type_error *>(&e)) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      MS_LOG(ERROR) << "wrong pybind11 runtime_error type.";
    }
  }
  return result.release().ptr();
}

static PyObject *TensorPython_SetItem(PyObject *self, PyObject *args) {
  PyObject *py_index = NULL, *py_value = NULL;
  if (!PyArg_ParseTuple(args, "|OO", &py_index, &py_value)) {
    return NULL;
  }
  py::object self_obj = py::reinterpret_borrow<py::object>(self);
  py::object py_index_obj = py::reinterpret_borrow<py::object>(py_index);
  py::object py_value_obj = py::reinterpret_borrow<py::object>(py_value);
  py::object result;
  try {
    result = TensorPybind::TensorSetItem(self_obj, py_index_obj, py_value_obj);
  } catch (const pybind11::error_already_set &e) {
    py::object exc_type = e.type();
    PyErr_SetString(PyExc_RuntimeError, e.what());
    if (exc_type.is(py::module::import("builtins").attr("IndexError"))) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (exc_type.is(py::module::import("builtins").attr("ValueError"))) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (exc_type.is(py::module::import("builtins").attr("TypeError"))) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      MS_LOG(ERROR) << "wrong pybind11 type.";
    }
  } catch (const std::runtime_error &e) {
    std::exception_ptr p = std::current_exception();
    if (dynamic_cast<const py::index_error *>(&e)) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (dynamic_cast<const py::value_error *>(&e)) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (dynamic_cast<const py::type_error *>(&e)) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      MS_LOG(ERROR) << "wrong pybind11 runtime_error type.";
    }
  }
  if (result.is(py::none())) {
    return NULL;
  }
  return result.release().ptr();
}

static PyObject *TensorPython_GetFlattenTensors(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyObject *py_tensor_list;

  if (!PyArg_ParseTuple(args, "O", &py_tensor_list)) {
    return nullptr;
  }

  TensorPtrList tensors;
  std::vector<TensorPy> tensorpys;
  Py_ssize_t len = PyList_Size(py_tensor_list);
  for (Py_ssize_t i = 0; i < len; ++i) {
    PyObject *item = PyList_GetItem(py_tensor_list, i);
    Py_INCREF(item);
    PyType<TensorPy> *tensor = (PyType<TensorPy> *)item;
    tensors.push_back(tensor->value.GetTensor());
    tensorpys.push_back(tensor->value);
  }
  TensorPtrList out_tensors = Tensor::GetFlattenedTensors(tensors);
  if (out_tensors.empty()) {
    Py_RETURN_NONE;
  }
  std::map<TypeId, OrderedSet<PyObject *>> chunk_map;
  for (auto &tensorpy : tensorpys) {
    auto owner_tensorpy = tensorpy.GetFlattenTensor();
    auto get_normalize_type = [](TypeId id) {
      if (id == kNumberTypeFloat) {
        // kNumberTypeFloat is an alias of kNumberTypeFloat32.
        return kNumberTypeFloat32;
      }
      return id;
    };
    auto chunk_dtype = get_normalize_type(tensorpy.GetDataType());
    chunk_map[chunk_dtype].add(owner_tensorpy);
  }
  py::list result_tensorpys;
  for (const auto& entry : chunk_map) {
      const auto& chunk_tensors = entry.second;
      for (const auto& tensor_obj : chunk_tensors) {
          result_tensorpys.append(tensor_obj);
      }
  }
  return result_tensorpys.release().ptr();
}

static PyObject *TensorPython_FlattenTensors(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyObject *py_tensor_list;
  size_t fusion_size = 0;
  if (!PyArg_ParseTuple(args, "O|k", &py_tensor_list, &fusion_size)) {
    return nullptr;
  }
  TensorPtrList tensors;
  std::vector<TensorPy> tensorpys;
  Py_ssize_t len = PyList_Size(py_tensor_list);
  for (Py_ssize_t i = 0; i < len; ++i) {
    PyObject *item = PyList_GetItem(py_tensor_list, i);
    PyType<TensorPy> *tensor = (PyType<TensorPy> *)item;
    tensors.push_back(tensor->value.GetTensor());
    tensorpys.push_back(tensor->value);
  }
  TensorPtrList out_tensors = Tensor::FlattenTensors(tensors, fusion_size);
  PyObject *resultList = PyList_New(out_tensors.size());
  int index = 0;
  for (auto &tensor : out_tensors) {
    std::make_shared<TensorPy>(tensor);
    PyObject *outTensor = TensorPythonInit(std::make_shared<TensorPy>(tensor));
    for (Py_ssize_t i = 0; i < len; ++i) {
      PyObject *item = PyList_GetItem(py_tensor_list, i);
      PyType<TensorPy> *tensorPython = (PyType<TensorPy> *)item;
      auto flatten = Tensor::GetFlattenedTensor(tensorPython->value.GetTensor());
      if (tensor == flatten) {
        tensorPython->value.SetFlattenTensor(outTensor);
      }
    }
    PyList_SetItem(resultList, index++, outTensor);
  }
  return resultList;
}

static PyObject *TensorPython_GetFusionSize(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyObject *py_tensor_list;

  if (!PyArg_ParseTuple(args, "O", &py_tensor_list)) {
    return nullptr;
  }

  TensorPtrList tensorpys;
  Py_ssize_t len = PyList_Size(py_tensor_list);
  for (Py_ssize_t i = 0; i < len; ++i) {
    PyObject *item = PyList_GetItem(py_tensor_list, i);
    Py_INCREF(item);
    PyType<TensorPy> *tensor = (PyType<TensorPy> *)item;
    tensorpys.push_back(tensor->value.GetTensor());
  }
  size_t out = Tensor::GetFusionSize(tensorpys);
  return PyLong_FromSize_t(out);
}

static PyObject *TensorPython_GetNewItem(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor().get();
  py::object result;
  try {
    result = TensorPybind::Item(*tensorTmp);
  } catch (const pybind11::error_already_set &e) {
    py::object exc_type = e.type();
    PyErr_SetString(PyExc_RuntimeError, e.what());
    if (exc_type.is(py::module::import("builtins").attr("IndexError"))) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (exc_type.is(py::module::import("builtins").attr("ValueError"))) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (exc_type.is(py::module::import("builtins").attr("TypeError"))) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      MS_LOG(ERROR) << "wrong pybind11 type.";
    }
  } catch (const std::runtime_error &e) {
    std::exception_ptr p = std::current_exception();
    if (dynamic_cast<const py::index_error *>(&e)) {
      PyErr_SetString(PyExc_IndexError, e.what());
    } else if (dynamic_cast<const py::value_error *>(&e)) {
      PyErr_SetString(PyExc_ValueError, e.what());
    } else if (dynamic_cast<const py::type_error *>(&e)) {
      PyErr_SetString(PyExc_TypeError, e.what());
    } else {
      MS_LOG(ERROR) << "wrong pybind11 runtime_error type.";
    }
  }
  return result.release().ptr();
}

static PyObject *TensorPython_HasAutoGrad(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.HasAutoGrad();
  return PyBool_FromLong(result);
}

static PyObject *TensorPython_GetHooks(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor().get();
  py::list result = pynative::autograd::RegisterHook::GetHooks(*tensorTmp);
  return result.release().ptr();
}

static PyObject *TensorPython_GetDataPtr(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  auto tensorTmp = tensor->value.GetTensor().get();
  uintptr_t dataPtr = TensorPybind::DataPtr(*tensorTmp);
  Py_INCREF(dataPtr);
  return reinterpret_cast<PyObject *>(dataPtr);
}

static PyObject *TensorPython_NeedContiguous(PyObject *self, PyObject *args, PyObject *kwargs) {
  PyType<TensorPy> *tensor = (PyType<TensorPy> *)self;
  bool result = tensor->value.NeedContiguous();
  return PyBool_FromLong(result);
}

static PyObject *TensorPython_getstate(PyObject *self, PyObject *args) {
  PyObject *state;
  if (self != nullptr) {
    state = self;
  } else {
    if (!PyArg_ParseTuple(args, "O", &state)) {
      return nullptr;
    }
  }

  PyType<TensorPy> *tensor = (PyType<TensorPy> *)state;
  auto tensorTmp = tensor->value.GetTensor().get();
  py::array numpy_array = TensorPybind::SyncAsNumpy(*tensorTmp);

  if (numpy_array == NULL) {
    return NULL;
  }
  py::tuple result = py::make_tuple(numpy_array);
  return result.release().ptr();
}

static PyObject *TensorPython_setstate(PyObject *self, PyObject *args) {
  PyObject *state;
  PyObject *tensor;
  if (!PyArg_ParseTuple(args, "OO", &tensor, &state)) {
    return nullptr;
  }
  if (!PyTuple_Check(state) || PyTuple_Size(state) != 1) {
    PyErr_SetString(PyExc_RuntimeError, "Invalid state!");
    return nullptr;
  }
  py::tuple t = py::reinterpret_borrow<py::tuple>(state);
  py::dict p;
  p["input_data"] = t[0].cast<py::array>();
  TensorPyPtr tensorPy = TensorPyImpl::InitTensorPy(p);
  PyType<TensorPy> *resultTensor = (PyType<TensorPy> *)tensor;
  if (resultTensor == nullptr) {
    PyErr_SetString(PyExc_RuntimeError, "Failed to create TensorPy object");
    return nullptr;
  }
  TensorPtr tensorP = TensorPyImpl::InitTensor(p);
  new (&resultTensor->value) TensorPy(tensorP);
  resultTensor->value.SetInitializer(TensorPyImpl::GetInitializerFromPython(p));
  resultTensor->value.SetConstArg(TensorPyImpl::GetConstArgFromPython(p));
  resultTensor->value.SetDevice(TensorPyImpl::GetDeviceFromPython(p));
  resultTensor->value.SetSymbolicShape(TensorPyImpl::GetSymbolicShapeFromPython(p));
  resultTensor->value.SetInitFinished(true);
  Py_INCREF(resultTensor);
  return reinterpret_cast<PyObject *>(resultTensor);
}

static PyMethodDef Tensor_methods[] = {
  {"set_param_info", (PyCFunction)TensorPython_set_paramInfo_, METH_STATIC | METH_VARARGS, "set param info"},
  {"asnumpy", (PyCFunction)TensorPython_asnumpy, METH_STATIC | METH_VARARGS, R"mydelimiter(
                             Convert tensor to numpy.ndarray.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> array = data.asnumpy()
                                 >>> array
                                 array([[1., 1., 1.],
                                        [1., 1., 1.]])
                             )mydelimiter"},
  {"data_sync", (PyCFunction)TensorPython_data_sync, METH_VARARGS, "Synchronize data with optional wait"},
  {"__repr__", (PyCFunction)TensorPython_repr, METH_NOARGS, "Return the string representation of the tensor."},
  {"from_numpy", TensorPython_from_numpy, METH_STATIC | METH_VARARGS, R"mydelimiter(
                             Creates a Tensor from a numpy.ndarray without copy.

                             Arg:
                                 array (numpy.ndarray): The input ndarray.

                             Returns:
                                 Tensor, tensor with shared data to input ndarray.

                             Examples:
                                 >>> a = np.ones((2, 3))
                                 >>> t = mindspore.Tensor.from_numpy(a)
                             )mydelimiter"},
  {"setitem_index_info", TensorIndex_setitem_index_info, METH_STATIC | METH_VARARGS, "Set item index information."},
  {"getitem_index_info", TensorIndex_getitem_index_info, METH_STATIC | METH_VARARGS, "Get item index information."},
  {"_is_flattened", TensorIndex_is_flattened, METH_STATIC | METH_VARARGS, "Index is flattened."},
  {"_is_test_stub", TensorPython_check_stub, METH_STATIC | METH_NOARGS, "Check if this is a test stub."},
  {"persistent_data_from_numpy", TensorPy_make_persistent_data_tensor, METH_VARARGS,
   R"mydelimiter(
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
                             )mydelimiter"},
  {"get_bytes", TensorPython_get_bytes, METH_VARARGS, R"mydelimiter(
                             Get raw data of tensor with type of bytes.

                             Returns:
                                 Bytes of tensor.

                             Examples:
                                 >>> import mindspore as ms
                                 >>> from mindspore import Tensor
                                 >>> x = ms.Tensor([1, 2, 3], ms.int16)
                                 >>> print(x.get_bytes())
                                 b'\x01\x00\x02\x00\x03\x00'
                             )mydelimiter"},
  {"convert_bytes_to_tensor", TensorPy_convert_bytes_to_tensor, METH_STATIC | METH_VARARGS,
   R"mydelimiter(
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
                             )mydelimiter"},
  {"_flush_from_cache", TensorPython_flush_from_cache, METH_NOARGS, R"mydelimiter(
                             Flush Cache data to Host if tensor is cache enable.

                             Returns:
                                 None.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data._flush_from_cache()
                             )mydelimiter"},
  {"is_persistent_data", TensorPython_is_persistent_data, METH_NOARGS, R"mydelimiter(
                             Check if tensor have persistent data.

                             Returns:
                                 Bool.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.is_persistent_data()
                             )mydelimiter"},
  {"asnumpy_of_slice_persistent_data", TensorPython_asnumpy_of_slice_persistent_data, METH_VARARGS,
   R"mydelimiter(
                             Convert tensor to numpy.ndarray of a slice.

                             Returns:
                                 numpy.ndarray.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2000000000, 256)))
                                 >>> data.asnumpy_of_slice_persistent_data(0, 1)
                             )mydelimiter"},
  {"is_init", TensorPython_is_init, METH_NOARGS, R"mydelimiter(
                             Get tensor init_flag.

                             Returns:
                                 bool, whether the tensor init.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.is_init()
                                 False
                             )mydelimiter"},
  {"set_init_flag", TensorPython_set_initFlag, METH_VARARGS, R"mydelimiter(
                             Set tensor init_flag.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.set_init_flag(True)
                             )mydelimiter"},
  {"dim", TensorPython_data_dim, METH_VARARGS, R"mydelimiter(
                             Get tensor's data dimension.

                             Returns:
                                 int, the dimension of tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((2, 3)))
                                 >>> data.dim()
                                 2
                             )mydelimiter"},
  {"assign_value_cpp", TensorPython_assign_value, METH_VARARGS, R"mydelimiter(
                             Assign another tensor value to this.

                             Arg:
                                 value (:class:`mindspore.tensor`): The value tensor.

                             Examples:
                                 >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                 >>> data2 = mindspore.Tensor(np.ones((2, 2), np.float32))
                                 >>> data.assign_value(data2)
                                 >>> data.shape
                                 (2, 2)
                             )mydelimiter"},
  {"set_dtype", TensorPython_set_dtype, METH_VARARGS, R"mydelimiter(
                              Set the tensor's data type.

                              Arg:
                                  dtype (:class:`mindspore.dtype`): The type of output tensor.

                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> data.set_dtype(mindspore.int32)
                                  mindspore.int32
                              )mydelimiter"},
  {"offload", TensorPython_offload, METH_VARARGS, R"mydelimiter(
                              Offload tensor data to file.

                              Arg:
                                  str : file path to save tensor data.
                              Returns:
                                  bool, whether the tensor offload success.
                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> data.offload('./test.data')
                                  True
                              )mydelimiter"},
  {"offload_file_path", TensorPython_get_offload_file_path, METH_NOARGS, R"mydelimiter(
                              Offload file path for tensor.

                              Returns:
                                 str, offload file path for tensor.
                              Examples:
                                  >>> data = mindspore.Tensor(np.ones((1, 2), np.float32))
                                  >>> ret = data.offload('./test.data')
                                  >>> ret = (data.offload_file_path() != '')
                                  True
                              )mydelimiter"},
  {"move_to", TensorPython_move_to, METH_VARARGS, R"mydelimiter(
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
                              )mydelimiter"},
  {"_set_user_data", TensorPy_set_user_data, METH_VARARGS, "Set user data for a tensor."},
  {"_get_user_data", TensorPy_get_user_data, METH_VARARGS, "Get user data for a tensor."},
  {"set_cast_dtype", (PyCFunction)TensorPython_set_cast_dtype, METH_VARARGS | METH_KEYWORDS,
   "Set the casting data type for the tensor."},
  {"wait_pipeline", (PyCFunction)TensorPython_execute_lazy_task, METH_NOARGS,
   "Execute pending tasks in the tensor pipeline."},
  {"is_contiguous", (PyCFunction)TensorPython_is_contiguous, METH_NOARGS,
   "Check if the tensor is contiguous in memory."},
  {"stride", (PyCFunction)TensorPython_get_stride, METH_NOARGS, "Get the stride of the tensor."},
  {"storage_offset", (PyCFunction)TensorPython_get_storage_offset, METH_NOARGS,
   "Get the storage offset of the tensor."},
  {"register_hook", (PyCFunction)RegisterTensorBackwardHook, METH_STATIC | METH_VARARGS,
   "Register a backward hook for a tensor."},
  {"remove_hook", (PyCFunction)RemoveTensorBackwardHook, METH_STATIC | METH_VARARGS,
   "Remove a backward hook for a tensor using its handle ID."},
  {"__str__", (PyCFunction)TensorPython_ToString, METH_NOARGS, "Return a string representation of the tensor."},
  {"_offload", (PyCFunction)TensorPython_SetOffload, METH_NOARGS, "Set offload for the tensor."},
  {"set_device_address", TensorPython_set_device_address, METH_VARARGS, "Set the device address for the tensor."},
  {"__getitem__", (PyCFunction)TensorPython_GetItem, METH_VARARGS, "Get item from TensorPy"},
  {"__setitem__", (PyCFunction)TensorPython_SetItem, METH_VARARGS, "Set item to TensorPy"},
  {"__getstate__", (PyCFunction)TensorPython_getstate, METH_STATIC | METH_VARARGS,
   "Get the state of the TensorPy object"},
  {"__setstate__", (PyCFunction)TensorPython_setstate, METH_STATIC | METH_VARARGS,
   "Set the state of the TensorPy object"},
  // todo
  {"_get_flattened_tensors", (PyCFunction)TensorPython_GetFlattenTensors, METH_STATIC | METH_VARARGS,
   "Flatten the input tensors."},
  {"_flatten_tensors", (PyCFunction)TensorPython_FlattenTensors, METH_STATIC | METH_VARARGS,
   "Flatten the input tensors."},
  {"_get_fusion_size", (PyCFunction)TensorPython_GetFusionSize, METH_STATIC | METH_VARARGS,
   "Flatten the input tensors."},
  // new 0103
  {"_item", (PyCFunction)TensorPython_GetNewItem, METH_VARARGS | METH_KEYWORDS, R"mydelimiter(
                            Return the value of this tensor as standard Python number.
                            This only works for tensors with one element.

                            Returns:
                                A scalar, type is defined by the dtype of the Tensor.

                            Examples:
                                # index is None:
                                >>> t = mindspore.Tensor([1])
                                >>> t.item()
                                1
                            )mydelimiter"},
  {"_has_auto_grad", (PyCFunction)TensorPython_HasAutoGrad, METH_VARARGS | METH_KEYWORDS, "HasAutoGrad."},
  {"hooks", (PyCFunction)TensorPython_GetHooks, METH_VARARGS | METH_KEYWORDS, "get hooks."},
  {"_data_ptr", (PyCFunction)TensorPython_GetDataPtr, METH_VARARGS | METH_KEYWORDS, "get Data ptr."},
  {"_need_contiguous", (PyCFunction)TensorPython_NeedContiguous, METH_VARARGS | METH_KEYWORDS, "need Contiguous."},
  // functions
  {"_to", (PyCFunction)TensorMethodTo_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Copy the tensor to a specified device or data type."},
  {"abs", (PyCFunction)TensorMethodAbs_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the absolute value of the tensor."},
  {"__abs__", (PyCFunction)TensorMethodAbs_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the absolute value of the tensor."},
  {"absolute", (PyCFunction)TensorMethodAbs_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the absolute value of the tensor."},
  {"acos", (PyCFunction)TensorMethodAcos_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse cosine of the tensor."},
  {"arccos", (PyCFunction)TensorMethodAcos_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse cosine of the tensor."},
  {"acosh", (PyCFunction)TensorMethodAcosh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse hyperbolic cosine of the tensor."},
  {"arccosh", (PyCFunction)TensorMethodAcosh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse hyperbolic cosine of the tensor."},
  {"add", (PyCFunction)TensorMethodAdd_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Add tensors element-wise."},
  {"__add__", (PyCFunction)TensorMethodAdd_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Add tensors element-wise."},
  {"add_", (PyCFunction)TensorMethodAdd__CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Add tensors element-wise."},
  {"__iadd__", (PyCFunction)TensorMethodAdd__CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Add tensors element-wise."},
  {"addbmm", (PyCFunction)TensorMethodAddbmm_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Add batch matrix multiplication result."},
  {"addmm", (PyCFunction)TensorMethodAddmm_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Add matrix multiplication result."},
  {"addmv", (PyCFunction)TensorMethodAddmv_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Add matrix-vector multiplication result."},
  {"all", (PyCFunction)TensorMethodAll_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if all elements of the tensor are True."},
  {"allclose", (PyCFunction)TensorMethodAllclose_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if all elements are close to a given value."},
  {"any", (PyCFunction)TensorMethodAny_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if any element of the tensor is True."},
  {"argmax", (PyCFunction)TensorMethodArgmax_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Find the index of the maximum value in the tensor."},
  {"argmin", (PyCFunction)TensorMethodArgmin_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Find the index of the minimum value in the tensor."},
  {"argsort", (PyCFunction)TensorMethodArgsort_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Sort the elements of the tensor and return the indices."},
  {"asin", (PyCFunction)TensorMethodAsin_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse sine of the tensor."},
  {"arcsin", (PyCFunction)TensorMethodAsin_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse sine of the tensor."},
  {"asinh", (PyCFunction)TensorMethodAsinh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse hyperbolic sine of the tensor."},
  {"arcsinh", (PyCFunction)TensorMethodAsinh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse hyperbolic sine of the tensor."},
  {"atan", (PyCFunction)TensorMethodAtan_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse tangent of the tensor."},
  {"arctan", (PyCFunction)TensorMethodAtan_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse tangent of the tensor."},
  {"atan2", (PyCFunction)TensorMethodAtan2_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse tangent of two tensors."},
  {"arctan2", (PyCFunction)TensorMethodAtan2_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse tangent of two tensors."},
  {"atanh", (PyCFunction)TensorMethodAtanh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse hyperbolic tangent of the tensor."},
  {"arctanh", (PyCFunction)TensorMethodAtanh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse hyperbolic tangent of the tensor."},
  {"bincount", (PyCFunction)TensorMethodBincount_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Count the number of occurrences of each value."},
  {"bitwise_not", (PyCFunction)TensorMethodBitwiseNot_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Perform bitwise NOT on the tensor."},
  {"ceil", (PyCFunction)TensorMethodCeil_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Round the tensor elements to the next integer."},
  {"chunk", (PyCFunction)TensorMethodChunk_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Split the tensor into chunks."},
  {"clamp", (PyCFunction)TensorMethodClamp_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Clamp the values of the tensor."},
  {"clip", (PyCFunction)TensorMethodClamp_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Clamp the values of the tensor."},
  {"clone", (PyCFunction)TensorMethodClone_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Create a copy of the tensor."},
  {"cos", (PyCFunction)TensorMethodCos_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Compute the cosine of the tensor."},
  {"cosh", (PyCFunction)TensorMethodCosh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the hyperbolic cosine of the tensor."},
  {"cumsum", (PyCFunction)TensorMethodCumsum_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the cumulative sum of the tensor."},
  {"div", (PyCFunction)TensorMethodDiv_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Divide tensors element-wise."},
  {"divide", (PyCFunction)TensorMethodDiv_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Divide tensors element-wise."},
  {"div_", (PyCFunction)TensorMethodDiv__CPyWrapper, METH_VARARGS | METH_KEYWORDS, "In-place division of tensors."},
  {"dot", (PyCFunction)TensorMethodDot_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the dot product of two tensors."},
  {"eq", (PyCFunction)TensorMethodEq_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensors are element-wise equal."},
  {"erf", (PyCFunction)TensorMethodErf_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the error function of the tensor."},
  {"erfc", (PyCFunction)TensorMethodErfc_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the complementary error function of the tensor."},
  {"exp", (PyCFunction)TensorMethodExp_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the exponential of the tensor."},
  {"exp_", (PyCFunction)TensorMethodExp__CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the exponential of the tensor."},   
  {"expand_as", (PyCFunction)TensorMethodExpandAs_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Expand the tensor to match the shape of another tensor."},
  {"expm1", (PyCFunction)TensorMethodExpm1_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute `exp(x) - 1` for each element."},
  {"fill_", (PyCFunction)TensorMethodFill__CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Fill the tensor with a specified value."},
  {"flatten", (PyCFunction)TensorMethodFlatten_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Flatten the tensor into one dimension."},
  {"floor", (PyCFunction)TensorMethodFloor_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Round the tensor elements to the nearest integer less than or equal to them."},
  {"fmod", (PyCFunction)TensorMethodFmod_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the element-wise modulus of the tensor."},
  {"frac", (PyCFunction)TensorMethodFrac_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the fractional part of each element."},
  {"gather", (PyCFunction)TensorMethodGather_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Gather values from the tensor based on indices."},
  {"gcd", (PyCFunction)TensorMethodGcd_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the greatest common divisor of the tensor."},
  {"greater", (PyCFunction)TensorMethodGreater_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are greater than a specified value."},
  {"gt", (PyCFunction)TensorMethodGreater_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are greater than a specified value."},
  {"greater_equal", (PyCFunction)TensorMethodGreaterEqual_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are greater than or equal to a specified value."},
  {"hardshrink", (PyCFunction)TensorMethodHardshrink_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Apply the hard shrinkage operator to the tensor."},
  {"histc", (PyCFunction)TensorMethodHistc_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the histogram of the tensor."},
  {"index_select", (PyCFunction)TensorMethodIndexSelect_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Select specific indices from the tensor."},
  {"inverse", (PyCFunction)TensorMethodInverse_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the inverse of the tensor."},
  {"isclose", (PyCFunction)TensorMethodIsclose_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are close to a given value."},
  {"isfinite", (PyCFunction)TensorMethodIsfinite_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are finite."},
  {"isinf", (PyCFunction)TensorMethodIsinf_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are infinite."},
  {"isneginf", (PyCFunction)TensorMethodIsneginf_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are negative infinity."},
  {"lerp", (PyCFunction)TensorMethodLerp_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Perform linear interpolation on the tensor."},
  {"less", (PyCFunction)TensorMethodLess_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are less than a specified value."},
  {"lt", (PyCFunction)TensorMethodLess_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are less than a specified value."},
  {"less_equal", (PyCFunction)TensorMethodLessEqual_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are less than or equal to a specified value."},
  {"le", (PyCFunction)TensorMethodLessEqual_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensor elements are less than or equal to a specified value."},
  {"log", (PyCFunction)TensorMethodLog_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the natural logarithm of the tensor."},
  {"log10", (PyCFunction)TensorMethodLog10_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the base-10 logarithm of the tensor."},
  {"log1p", (PyCFunction)TensorMethodLog1p_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the natural logarithm of `1 + tensor`."},
  {"log2", (PyCFunction)TensorMethodLog2_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the base-2 logarithm of the tensor."},
  {"logical_and", (PyCFunction)TensorMethodLogicalAnd_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Perform logical AND on the tensor."},
  {"logical_not", (PyCFunction)TensorMethodLogicalNot_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Perform logical NOT on the tensor."},
  {"logical_or", (PyCFunction)TensorMethodLogicalOr_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Perform logical OR on the tensor."},
  {"masked_fill", (PyCFunction)TensorMethodMaskedFill_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Fill elements of the tensor with a specified value where the mask is True."},
  {"masked_fill_", (PyCFunction)TensorMethodMaskedFill__CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "In-place operation: Fill elements of the tensor with a specified value where the mask is True."},
  {"masked_select", (PyCFunction)TensorMethodMaskedSelect_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Select elements from the tensor where the mask is True."},
  {"matmul", (PyCFunction)TensorMethodMatmul_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Matrix multiplication of tensors."},
  {"max", (PyCFunction)TensorMethodMax_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the maximum value of the tensor."},
  {"maximum", (PyCFunction)TensorMethodMaximum_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the element-wise maximum of the tensor."},
  {"mean", (PyCFunction)TensorMethodMean_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Compute the mean of the tensor."},
  {"median", (PyCFunction)TensorMethodMedian_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the median of the tensor."},
  {"min", (PyCFunction)TensorMethodMin_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the minimum value of the tensor."},
  {"minimum", (PyCFunction)TensorMethodMinimum_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the element-wise minimum of the tensor."},
  {"mm", (PyCFunction)TensorMethodMm_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Matrix multiplication of tensors."},
  {"mul", (PyCFunction)TensorMethodMul_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Multiply tensors element-wise."},
  {"mul_", (PyCFunction)TensorMethodMul__CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Multiply tensors element-wise."},
  {"nan_to_num", (PyCFunction)TensorMethodNanToNum_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Replace NaN values with a specified number."},
  {"nansum", (PyCFunction)TensorMethodNansum_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the sum of elements, treating NaNs as zero."},
  {"narrow", (PyCFunction)TensorMethodNarrow_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Narrow the tensor to a sub-region."},
  {"neg", (PyCFunction)TensorMethodNeg_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Negate the tensor."},
  {"negative", (PyCFunction)TensorMethodNeg_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Negate the tensor."},
  {"new_ones", (PyCFunction)TensorMethodNewOnes_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Create a new tensor filled with ones."},
  {"new_zeros", (PyCFunction)TensorMethodNewZeros_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Create a new tensor filled with zeros."},
  {"not_equal", (PyCFunction)TensorMethodNotEqual_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensors are element-wise not equal."},
  {"ne", (PyCFunction)TensorMethodNotEqual_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Check if tensors are element-wise not equal."},
  {"outer", (PyCFunction)TensorMethodOuter_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the outer product of two tensors."},
  {"pow", (PyCFunction)TensorMethodPow_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Raise each element of the tensor to a power."},
  {"__pow__", (PyCFunction)TensorMethodPow_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Raise each element of the tensor to a power."},
  {"prod", (PyCFunction)TensorMethodProd_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the product of all elements of the tensor."},
  {"reciprocal", (PyCFunction)TensorMethodReciprocal_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the reciprocal of the tensor."},
  {"remainder", (PyCFunction)TensorMethodRemainder_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the element-wise remainder of division."},
  {"repeat_interleave", (PyCFunction)TensorMethodRepeatInterleave_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Repeat tensor elements along a specified dimension."},
  {"reshape", (PyCFunction)TensorMethodReshape_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Reshape the tensor to a new shape."},
  {"round", (PyCFunction)TensorMethodRound_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Round tensor elements to the nearest integer."},
  {"rsqrt", (PyCFunction)TensorMethodRsqrt_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the reciprocal of the square root of the tensor."},
  {"scatter", (PyCFunction)TensorMethodScatter_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Scatter values into a tensor at specified indices."},
  {"scatter_", (PyCFunction)TensorMethodScatter__CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "In-place scatter values into a tensor at specified indices."},
  {"scatter_add", (PyCFunction)TensorMethodScatterAdd_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "In-place add values into a tensor at specified indices."},
  {"select", (PyCFunction)TensorMethodSelect_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Select a specific index from the tensor along a dimension."},
  {"sigmoid", (PyCFunction)TensorMethodSigmoid_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the sigmoid of the tensor."},
  {"sin", (PyCFunction)TensorMethodSin_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the sine of each element in the tensor."},
  {"sinc", (PyCFunction)TensorMethodSinc_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the sinc function of the tensor."},
  {"sinh", (PyCFunction)TensorMethodSinh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the hyperbolic sine of the tensor."},
  {"sort", (PyCFunction)TensorMethodSort_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Sort the tensor along a specified dimension."},
  {"split", (PyCFunction)TensorMethodSplit_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Split the tensor into multiple sub-tensors."},
  {"sqrt", (PyCFunction)TensorMethodSqrt_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the square root of each element in the tensor."},
  {"square", (PyCFunction)TensorMethodSquare_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Square each element in the tensor."},
  {"std", (PyCFunction)TensorMethodStd_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the standard deviation of the tensor."},
  {"sub", (PyCFunction)TensorMethodSub_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Subtract tensors element-wise."},
  {"__isub__", (PyCFunction)TensorMethodSub_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "In-place subtraction of tensors."},
  {"__sub__", (PyCFunction)TensorMethodSub_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Subtract tensors element-wise."},
  {"sub_", (PyCFunction)TensorMethodSub__CPyWrapper, METH_VARARGS | METH_KEYWORDS, "In-place subtraction of tensors."},
  {"subtract", (PyCFunction)TensorMethodSubtract_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Subtract tensors element-wise."},
  {"sum", (PyCFunction)TensorMethodSum_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the sum of all elements in the tensor."},
  {"t", (PyCFunction)TensorMethodT_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Transpose the tensor."},
  {"tan", (PyCFunction)TensorMethodTan_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the tangent of each element in the tensor."},
  {"tanh", (PyCFunction)TensorMethodTanh_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the hyperbolic tangent of the tensor."},
  {"tile", (PyCFunction)TensorMethodTile_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Tile the tensor to a new shape."},
  {"to", (PyCFunction)TensorMethodTo_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Copy the tensor to a specified device or data type."},
  {"topk", (PyCFunction)TensorMethodTopk_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Return the top-k largest elements along a specified dimension."},
  {"transpose", (PyCFunction)TensorMethodTranspose_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Return the top-k largest elements along a specified dimension."},
  {"tril", (PyCFunction)TensorMethodTril_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Return the lower triangular part of the tensor."},
  {"triu", (PyCFunction)TensorMethodTriu_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Return the upper triangular part of the tensor."},
  {"true_divide", (PyCFunction)TensorMethodTrueDivide_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Perform true division on the tensor."},
  {"trunc", (PyCFunction)TensorMethodTrunc_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Compute the truncated values of the tensor."},
  {"type_as", (PyCFunction)TensorMethodTypeAs_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Cast the tensor to the same type as another tensor."},
  {"unbind", (PyCFunction)TensorMethodUnbind_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Unbind a tensor along a specified dimension."},
  {"unique", (PyCFunction)TensorMethodUnique_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Return the unique elements of the tensor."},
  {"unsqueeze", (PyCFunction)TensorMethodUnsqueeze_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Add a dimension of size one at a specified position."},
  {"var", (PyCFunction)TensorMethodVar_CPyWrapper, METH_VARARGS | METH_KEYWORDS, "Compute the variance of the tensor."},
  {"view_as", (PyCFunction)TensorMethodViewAs_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Reshape the tensor to match the shape of another tensor."},
  {"where", (PyCFunction)TensorMethodWhere_CPyWrapper, METH_VARARGS | METH_KEYWORDS,
   "Return elements of the tensor based on a condition."},
  {NULL, NULL, 0, NULL}};

static void TensorPy_pydealloc(PyObject *obj) {
    PyType<TensorPy> *self = reinterpret_cast<PyType<TensorPy> *>(obj);
    // 调用 TensorPy 的析构函数
    if (self->value.IsInitFinished()) {
      self->value.~TensorPy();
    }
    // 释放 Python 对象本身的内存
    Py_TYPE(self)->tp_free((PyObject *)self);
}

void RegPyTensor(py::module *m) {
  // RegTensorPy(m);
  PyHeapTypeObject *heap_type = reinterpret_cast<PyHeapTypeObject *>(PyType_Type.tp_alloc(&PyType_Type, 0));
  if (!heap_type) {
    MS_LOG(ERROR) << "heap_type is null";
    return;
  }

  static const char *type_name = "TensorPy";
  PyObjectPtr name = SafePtr1(PyUnicode_FromString(type_name));
  PyObjectPtr qualname = SafePtr1(PyUnicode_FromString(type_name));

  heap_type->ht_name = name.release();
  heap_type->ht_qualname = qualname.release();
  TensorPyType = &heap_type->ht_type;
  TensorPyType->tp_name = type_name;
  TensorPyType->tp_basicsize = sizeof(PyType<TensorPy>);
  TensorPyType->tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HEAPTYPE;
  TensorPyType->tp_new = TensorPy_pynew;
  TensorPyType->tp_init = TensorPy_pyinit;
  TensorPyType->tp_methods = Tensor_methods;
  TensorPyType->tp_getset = PyTensorPython_getseters;
  TensorPyType->tp_doc = PyDoc_STR("MsTensor objects!!!");
  TensorPyType->tp_dealloc = TensorPy_pydealloc;
  if (PyType_Ready(TensorPyType) < 0) {
    MS_LOG(ERROR) << "TensorPyType ready < 0";
    return;
  }
  // set __module__
  PyObject *module_name = PyUnicode_FromString("mindspore._c_expression");
  if (module_name == NULL) {
    return;
  }
  if (PyObject_SetAttrString((PyObject *)TensorPyType, "__module__", module_name) < 0) {
    Py_DECREF(module_name);
    return;
  }
  Py_DECREF(module_name);
  PyObject *abc_meta = PyImport_ImportModule("abc");
  if (abc_meta == nullptr) {
    PyErr_Print();
    return;
  }
  PyObject *ABCMeta = PyObject_GetAttrString(abc_meta, "ABCMeta");
  if (ABCMeta == nullptr) {
    PyErr_Print();
    return;
  }
  if (PyObject_SetAttrString(reinterpret_cast<PyObject *>(TensorPyType), "__metaclass__", ABCMeta) < 0) {
    PyErr_Print();
    return;
  }
  setTensorPyType(TensorPyType);
  TensorPyType = getTensorPyType();
  m->add_object("TensorPy", reinterpret_cast<PyObject *>(TensorPyType));
}

void RegMetaTensor(const py::module *m) {
  // Define TensorData as a python class so that ownership of tensor data can be managed.
  (void)py::class_<TensorData, TensorDataPtr>(*m, "_TensorData");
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

py::object CSRTensorPy::GetIndices(const CSRTensorPtr &csr_tensor) {
  auto tensorpy = std::make_shared<TensorPy>(csr_tensor->GetIndices());
  PyObject *tensor_py = TensorPythonInit(tensorpy);
  py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
  return tensor_obj;
}

py::object CSRTensorPy::GetValues(const CSRTensorPtr &csr_tensor) {
  auto tensorpy = std::make_shared<TensorPy>(csr_tensor->GetValues());
  PyObject *tensor_py = TensorPythonInit(tensorpy);
  py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
  return tensor_obj;
}

void RegCSRTensor(const py::module *m) {
  // Define python CSRTensor class.
  (void)py::class_<CSRTensor, std::shared_ptr<CSRTensor>>(*m, "CSRTensor")
    .def(py::init(
           [](const py::object &indptr, const py::object &indices, const py::object &values, const py::tuple &shape) {
             return std::make_shared<CSRTensor>(ConvertToTensor(indptr), ConvertToTensor(indices),
                                                ConvertToTensor(values), GetShapeFromTuple(shape));
           }),
         py::arg("indptr"), py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const py::object &csr_tensor) {
           auto csr_tensor_ = csr_tensor.cast<CSRTensorPtr>().get();
           return std::make_shared<CSRTensor>(*csr_tensor_);
         }),
         py::arg("input"))
    .def_property_readonly("_shape", CSRTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &CSRTensor::Dtype)
    .def_property_readonly("_indptr", &CSRTensor::GetIndptr)
    .def_property_readonly("_indices", CSRTensorPy::GetIndices)
    .def_property_readonly("_values", CSRTensorPy::GetValues)
    .def("__str__", &CSRTensor::ToString)
    .def("__repr__", &CSRTensor::ToString);
}

py::tuple COOTensorPy::GetPyTupleShape(const COOTensor &coo_tensor) { return GetSparseTensorShape(coo_tensor); }

py::object COOTensorPy::GetIndices(const COOTensorPtr &coo_tensor) {
  auto tensorpy = std::make_shared<TensorPy>(coo_tensor->GetIndices());
  PyObject *tensor_py = TensorPythonInit(tensorpy);
  py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
  return tensor_obj;
}

py::object COOTensorPy::GetValues(const COOTensorPtr &coo_tensor) {
  auto tensorpy = std::make_shared<TensorPy>(coo_tensor->GetValues());
  PyObject *tensor_py = TensorPythonInit(tensorpy);
  py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
  return tensor_obj;
}

void RegCOOTensor(const py::module *m) {
  // Define python COOTensor class.
  (void)py::class_<COOTensor, std::shared_ptr<COOTensor>>(*m, "COOTensor")
    .def(py::init([](const py::object &indices, const py::object &values, const py::tuple &shape) {
           return std::make_shared<COOTensor>(ConvertToTensor(indices), ConvertToTensor(values),
                                              GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const py::object &coo_tensor) {
           auto coo_tensor_ = coo_tensor.cast<COOTensorPtr>().get();
           return std::make_shared<COOTensor>(*coo_tensor_);
         }),
         py::arg("input"))
    .def_property_readonly("_shape", COOTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &COOTensor::Dtype)
    .def_property_readonly("_indices", COOTensorPy::GetIndices)
    .def_property_readonly("_values", COOTensorPy::GetValues)
    .def("__str__", &COOTensor::ToString)
    .def("__repr__", &COOTensor::ToString);
}

py::tuple RowTensorPy::GetPyTupleShape(const RowTensor &row_tensor) { return GetSparseTensorShape(row_tensor); }

py::object RowTensorPy::GetIndices(const RowTensorPtr &row_tensor) {
  auto tensorpy = std::make_shared<TensorPy>(row_tensor->GetIndices());
  PyObject *tensor_py = TensorPythonInit(tensorpy);
  py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
  return tensor_obj;
}

py::object RowTensorPy::GetValues(const RowTensorPtr &row_tensor) {
  auto tensorpy = std::make_shared<TensorPy>(row_tensor->GetValues());
  PyObject *tensor_py = TensorPythonInit(tensorpy);
  py::object tensor_obj = py::reinterpret_borrow<py::object>(tensor_py);
  return tensor_obj;
}

void RegRowTensor(const py::module *m) {
  // Define python RowTensor class.
  (void)py::class_<RowTensor, std::shared_ptr<RowTensor>>(*m, "RowTensor")
    .def(py::init([](const py::object &indices, const py::object &values, const py::tuple &shape) {
           return std::make_shared<RowTensor>(ConvertToTensor(indices), ConvertToTensor(values),
                                              GetShapeFromTuple(shape));
         }),
         py::arg("indices"), py::arg("values"), py::arg("shape"))
    .def(py::init([](const py::object &row_tensor) {
           auto row_tensor_ = row_tensor.cast<RowTensorPtr>().get();
           return std::make_shared<RowTensor>(*row_tensor_);
         }),
         py::arg("input"))
    .def_property_readonly("_shape", RowTensorPy::GetPyTupleShape)
    .def_property_readonly("_dtype", &RowTensor::Dtype)
    .def_property_readonly("_indices", RowTensorPy::GetIndices)
    .def_property_readonly("_values", RowTensorPy::GetValues)
    .def("__str__", &RowTensor::ToString)
    .def("__repr__", &RowTensor::ToString);
}

}  // namespace tensor
}  // namespace mindspore
