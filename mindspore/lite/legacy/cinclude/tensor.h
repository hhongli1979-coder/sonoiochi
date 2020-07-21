/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_INCLUDE_TENSOR_C_H_
#define PREDICT_INCLUDE_TENSOR_C_H_

#include "cinclude/ms_collection.h"
#include "schema_c/ms_generated.h"


#define MSPREDICT_API __attribute__((visibility("default")))

namespace mindspore {
namespace predict_c {
///\brief Allocator defined by MindSpore predict
///
///\note List public class and interface for reference.
class Allocator;

struct QuantArg {
  double scale;
  int32_t zeroPoint;
};


///\brief Tensor defined by MindSpore predict
class MSPREDICT_API Tensor {
 public:
  Tensor();

  Tensor(DataType dt, const Vector<int64_t>& dims, Format format, Allocator* alloc = nullptr);

  Tensor(const Tensor& that);

  ///\brief Destructor of MindSpore predict tensor
  ~Tensor();

  Tensor& operator= (const Tensor& that) = delete;

  ///\brief Get MindSpore predict tensor
  ///
  ///\param[in] tensordef Tensor definition of the tensor.
  ///
  ///\return Address of MindSpore predict tensor.
  static Tensor *CopyFromTensorDef(const TensorDef *tensordef);

  inline void SetRefCount(size_t count){
    refCount = count;
  }

  inline size_t RefCount(){
    return refCount;
  }

  ///\brief Get data of MindSpore predict tensor
  ///
  ///\return Address of MindSpore predict tensor data.
  void *GetData() const;

  ///\brief Get data type of MindSpore predict tensor
  ///
  ///\return Data Type of the tensor.
  DataType GetDataType() const;

  ///\brief Set data type of MindSpore predict tensor
  ///
  ///\param[in] dt Data Type of the tensor, see introduction to 'enum DataType'
  /// for supported type.
  void SetDataType(DataType dt){
    type = dt;
  }

  ///\brief Get number of dimension of MindSpore predict tensor
  ///
  ///\return Number of dimension of the MindSpore predict tensor.
  int GetNDim() const;

  ///\brief Get dimension of MindSpore predict tensor
  ///
  ///\return Dimension of the MindSpore predict tensor.
  Vector<int64_t> GetDims() const;

  ///\brief Set dimension of MindSpore predict tensor
  ///
  ///\param[in] dims Vector that has values of dimension.
  void SetDims(const Vector<int64_t> &dims);

  ///\brief Get format of MindSpore predict tensor
  ///
  ///\return Format of the MindSpore predict tensor.
  Format GetFormat() const { return format; }

  ///\brief Set format of MindSpore predict tensor
  ///
  ///\param[in] format Format of the tensor.
  void SetFormat(Format format) { this->format = format; }

  ///\brief Get shape size of MindSpore predict tensor
  ///
  ///\return Shape size of MindSpore predict tensor.
  size_t GetShapeSize() const;

  ///\brief Get element size of MindSpore predict tensor
  ///
  ///\return Element size of MindSpore predict tensor.
  size_t GetElementSize() const;

  ///\brief Get data size of MindSpore predict tensor
  ///
  ///\return Data size of MindSpore predict tensor.
  size_t GetDataSize() const;

  ///\brief Get scale of quantized MindSpore predict tensor
  ///
  ///\return Scale of quantized MindSpore predict tensor.
  void AddQuantParam(const QuantArg &quantArg);

  ///\brief Get scale of quantized MindSpore predict tensor
  ///
  ///\return Scale of quantized MindSpore predict tensor.
  Vector<QuantArg> GetQuantParams() const;

  ///\brief Get element size of MindSpore predict tensor in NC4HW4 format
  ///
  ///\param[in] isNhwc Whether the current format is NHWC.
  ///
  ///\return Element size of MindSpore predict tensor in NC4HW4 format.
  size_t GetNC4HW4ElementSize(bool isNhwc);

  ///\brief Get data size of MindSpore predict tensor in NC4HW4 format
  ///
  ///\param[in] isNhwc Whether the current format is NHWC.
  ///
  ///\return Data size of MindSpore predict tensor in NC4HW4 format.
  size_t GetNC4HW4DataSize(bool isNhwc);

  ///\brief Malloc data for the MindSpore predict tensor
  ///
  ///\param[in] allocator The malloc source for data.
  ///\param[in] refCount The reference count of the data.
  ///
  ///\return The result of fuction.
  int MallocData();

  int ReallocData();

  ///\brief Free the data of MindSpore predict tensor
  void FreeData();

  void ResetData();

  ///\brief Compare data size of MindSpore predict tensor in NC4HW4 format
  ///
  ///\param[in] dst The compare tensor
  ///
  ///\return The result of fuction.
  bool CompareShape(const Tensor &dst);

  ///\brief Compare shape of MindSpore predict tensor with another shape
  ///
  ///\param[in] other The compare shape infomation
  ///
  ///\return The result of fuction.
  bool CompareShape(const Vector<int64_t> &other);

  ///\brief Get height of MindSpore predict tensor
  ///
  ///\return Height of MindSpore predict tensor.
  int64_t Height() const;

  ///\brief Get width of MindSpore predict tensor
  ///
  ///\return Width of MindSpore predict tensor.
  int64_t Width() const;

  ///\brief Get channel of MindSpore predict tensor
  ///
  ///\return Channel of MindSpore predict tensor.
  int64_t Channel() const;

  ///\brief Get batch of MindSpore predict tensor
  ///
  ///\return Batch of MindSpore predict tensor.
  int64_t Batch() const;

  ///\brief Get stride of MindSpore predict tensor
  ///
  ///\param[in] index the index of stride.
  ///
  ///\return Stride of MindSpore predict tensor.
  int64_t Stride(int index) const;

  void SetStride();

  static size_t DataWidth(DataType dt);

 private:
  //bool isScale = false;
  Format format;
  DataType type;
  Vector<int64_t> dims;
  int refCount = -1;
  void* data = nullptr;
  Vector<QuantArg> quantParams;
  //Allocator* allocator = nullptr;
};
}  // namespace predict
}  // namespace mindspore

#endif  // PREDICT_INCLUDE_TENSOR_H_
