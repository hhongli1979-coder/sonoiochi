#ifndef UTILS_ATB_COMMON_H
#define UTILS_ATB_COMMON_H

#include "ms_extension.h"
#include <acl/acl.h>
#include <atb/atb_infer.h>
#include <atb/infer_op_params.h>
#include "operation_create.h"
// ms inner files
#include "ir/dtype/type_id.h"
#include "mindspore/ccsrc/pyboost/functions/auto_generate/functions.h"

using Tensor = mindspore::tensor::Tensor;
using TensorPtr = mindspore::tensor::TensorPtr;
using BaseTensor = mindspore::tensor::BaseTensor;
using BaseTensorPtr = mindspore::tensor::BaseTensorPtr;
using BaseTensorPtrList = mindspore::tensor::BaseTensorPtrList;

atb::Tensor AtbTensor(const BaseTensorPtr &t);

class ParamSetter {
 public:
  ParamSetter &Input(const BaseTensorPtr &tensor);
  ParamSetter &Input(const std::optional<BaseTensorPtr> &tensor);
  ParamSetter &Output(const BaseTensorPtr &tensor);
  atb::VariantPack variantPack;
};

#define CHECK_ATB_RET(op, st, func)                                                                \
  do {                                                                                             \
    if (st != 0) {                                                                                 \
      MS_LOG(EXCEPTION) << "ATB function [" #func "] result error. st=" << st << ", op is " << op; \
    }                                                                                              \
  } while (0);

void MsRunAtbOp(atb::Operation *op, const BaseTensorPtrList &inputs, const BaseTensorPtrList &outputs);
#endif
