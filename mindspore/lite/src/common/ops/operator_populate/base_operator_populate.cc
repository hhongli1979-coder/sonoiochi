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
#include "src/common/ops/operator_populate/operator_populate_register.h"
#include "nnacl/where_parameter.h"
#include "nnacl/sparse_to_dense_parameter.h"
#include "nnacl/transpose.h"
#include "nnacl/triu_tril.h"
#include "nnacl/unique_fp32.h"
#include "nnacl/scatter_nd_parameter.h"
#include "ops/assert.h"
#include "ops/where.h"
#include "ops/unsorted_segment_sum.h"
#include "ops/unique.h"
#include "ops/triu.h"
#include "ops/tril.h"
#include "ops/transpose.h"
#include "ops/sparse_to_dense.h"
#include "ops/sparse_segment_sum.h"
#include "ops/sparse_reshape.h"
#include "ops/sparse_fill_empty_rows.h"
#include "ops/size.h"
#include "ops/shape.h"
#include "ops/select.h"
#include "ops/scatter_nd_update.h"
#include "ops/tensor_scatter_add.h"
#include "ops/scatter_nd.h"

namespace mindspore {
namespace lite {
template <typename T>
OpParameter *PopulateOpParameter(const BaseOperatorPtr &base_operator) {
  MS_CHECK_TRUE_RET(base_operator != nullptr, nullptr);
  auto op_parameter_ptr = reinterpret_cast<OpParameter *>(malloc(sizeof(T)));
  if (op_parameter_ptr == nullptr) {
    MS_LOG(ERROR) << "Make OpParameter ptr failed";
    return nullptr;
  }
  memset(op_parameter_ptr, 0, sizeof(T));
  auto name = base_operator->name();
  auto iter = kOpNameWithPrimitiveType.find(name);
  if (iter == kOpNameWithPrimitiveType.end()) {
    MS_LOG(ERROR) << "Can not find ParameterPtrGen : " << name;
    free(op_parameter_ptr);
    return nullptr;
  }
  op_parameter_ptr->type_ = iter->second;
  return reinterpret_cast<OpParameter *>(op_parameter_ptr);
}

#define REG_OP_BASE_POPULATE(op)   \
  using mindspore::ops::kName##op; \
  REG_OPERATOR_POPULATE(kName##op, PopulateOpParameter<OpParameter>)

#define REG_OP_DEFAULT_POPULATE(op) \
  using mindspore::ops::kName##op;  \
  REG_OPERATOR_POPULATE(kName##op, PopulateOpParameter<op##Parameter>)

REG_OP_BASE_POPULATE(Assert)
REG_OP_BASE_POPULATE(UnsortedSegmentSum)
REG_OP_BASE_POPULATE(SparseSegmentSum)
REG_OP_BASE_POPULATE(SparseReshape)
REG_OP_BASE_POPULATE(SparseFillEmptyRows)
REG_OP_BASE_POPULATE(Size)
REG_OP_BASE_POPULATE(Shape)
REG_OP_BASE_POPULATE(Select)

REG_OP_DEFAULT_POPULATE(SparseToDense)
REG_OP_DEFAULT_POPULATE(Transpose)
REG_OP_DEFAULT_POPULATE(Tril)
REG_OP_DEFAULT_POPULATE(Triu)
REG_OP_DEFAULT_POPULATE(Where)
REG_OP_DEFAULT_POPULATE(Unique)
REG_OPERATOR_POPULATE(ScatterNdUpdate, ScatterNdParameter)
REG_OPERATOR_POPULATE(TensorScatterAdd, ScatterNdParameter)
REG_OP_DEFAULT_POPULATE(ScatterNd)
}  // namespace lite
}  // namespace mindspore
