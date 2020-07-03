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

#ifndef PREDICT_SRC_OP_H_
#define PREDICT_SRC_OP_H_

#include "csrc/inner_context.h"
#include "cinclude/tensor.h"
#include "cinclude/errorcode.h"
#include "common_c/mslog.h"
#include "cinclude/ms_collection.h"

#define MSPREDICT_API __attribute__((visibility("default")))

namespace mindspore {
namespace predict_c {
enum OP_ARCH { kCPU, kGPU, kNPU, kCPUInferShape, OP_ARCH_MAX };

#define OP_MAX_SIZE (OpT_MAX*10 + OP_ARCH_MAX)

struct MSPREDICT_API OpDesc {
  OP_ARCH arch;
  OpT type;

  bool operator<(const OpDesc &dst) const {
    if (arch != dst.arch) {
      return arch < dst.arch;
    } else {
      return type < dst.type;
    }
  }

  size_t Index() const {
    return type*10 + arch;
  }

};

class MSPREDICT_API OpBase {
 public:
  OpBase();
  virtual ~OpBase();
  OpBase(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs, const OpDef *op,
               const InnerContext *ctx){
    if (op->inputIndex() != nullptr && op->outputIndex() != nullptr) {
      opDef = op;
      inputSize = opDef->inputIndex()->size();
      outputSize = opDef->outputIndex()->size();
      quantType = opDef->quantType();
    }

  };
  virtual int Execute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) = 0;
  virtual int Init(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) = 0;
  virtual int InferShape(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) {
    if (outputs.size() >= 1 && inputs.size() >= 1) {
      outputs[0]->SetDims(inputs[0]->GetDims());
      outputs[0]->SetFormat(inputs[0]->GetFormat());
      outputs[0]->SetDataType(inputs[0]->GetDataType());
      return RET_OK;
    } else {
      MS_LOGE("Op %s's inputTensor or outputTensor is invalid", GetOpName().c_str());
      return RET_ERROR;
    }
  }

  inline int PreExecute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                 Format executeFormat = Format_NC4HW4){
    return 0;
  }
  inline int PostExecute(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                  Format executeFormat = Format_NC4HW4){
    return 0;
  }


  virtual int ReSize(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs) { return RET_OK; }
  String GetOpName() { return name; }

 protected:
  //   const InnerContext& cxt; //operator execution context
  //    const mindspore::predict_c::NodeDefT *node;
  const OpDesc *desc;
  String name;
  QuantType quantType = QuantType_QUANT_NONE;
  const OpDef *opDef;
  size_t inputSize = 1;
  size_t outputSize = 1;

};

typedef OpBase *(*OpCreator)(const Vector<Tensor *> &inputs, const Vector<Tensor *> &outputs,
                             const OpDef &opDef, const InnerContext *ctx, const OpDesc &desc);

inline OpT GetOpType(const OpDef &opDef) { return opDef.attr_type(); }
inline String GetOpTypeName(const OpDef &opDef) { return EnumNameOpT(GetOpType(opDef)); }

}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OP_H_
