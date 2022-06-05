/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "nnacl/kernel/gather.h"
#include "nnacl/base/gather_base.h"
#include "nnacl/gather_parameter.h"
#include "nnacl/op_base.h"

typedef struct GatherStru {
  KernelBase base;
  int64_t limit;
  int32_t *index;
  int64_t index_num;
} GatherStru;

int gather_prepare(struct KernelBase *self) {
  GatherStru *gather = (GatherStru *)self;
  GatherParameter *param = (GatherParameter *)gather->base.param;
  param->axis_ = ((int *)(self->in[THIRD_INPUT].data_))[0];
  return NNACL_OK;
}

int gather_resize(struct KernelBase *self) {
  GatherStru *gather = (GatherStru *)self;
  const int *in_shape = gather->base.in[FIRST_INPUT].shape_;
  size_t in_rank = gather->base.in[FIRST_INPUT].shape_size_;
  GatherParameter *param = (GatherParameter *)gather->base.param;
  if (param->axis_ < 0) {
    param->axis_ += in_rank;
  }
  MS_CHECK_TRUE_RET(param->axis_ >= 0 && param->axis_ < in_rank, NNACL_ERR);
  gather->limit = in_shape[param->axis_];
  gather->index_num = GetElementNum(gather->base.in + SECOND_INPUT);
  int64_t byte_inner_size = (int64_t)TypeIdCToSize((TypeIdC)gather->base.out[FIRST_INPUT].data_type_);
  for (int i = param->axis_ + 1; i < in_rank; ++i) {
    byte_inner_size *= in_shape[i];
  }
  param->byte_inner_ = byte_inner_size;
  return NNACL_OK;
}

int gather_release(struct KernelBase *self) { return NNACL_OK; }

int gather_to_int_index(struct GatherStru *gather, bool is_int_index) {
  const void *origin_index = gather->base.in[SECOND_INPUT].data_;
  MS_CHECK_TRUE_RET(origin_index != NULL, NNACL_ERR);
  if (!is_int_index) {
    gather->index =
      (int32_t *)(gather->base.env->alloc(gather->base.env->allocator, sizeof(int32_t) * gather->index_num));
    MS_CHECK_TRUE_RET(gather->index != NULL, NNACL_ERR);
    int data_type = gather->base.in[SECOND_INPUT].data_type_;
    int32_t *index = gather->index;
    int64_t index_num = gather->index_num;
    switch (data_type) {
      case kNumberTypeInt64:
        for (int i = 0; i < index_num; i++) {
          index[i] = (int32_t)((int64_t *)origin_index)[i];
        }
        break;
      case kNumberTypeFloat:
      case kNumberTypeFloat32:
        for (int i = 0; i < index_num; i++) {
          index[i] = (int32_t)((float *)origin_index)[i];
        }
        break;
#ifdef ENABLE_FP16
      case kNumberTypeFloat16:
        for (int i = 0; i < index_num; i++) {
          index[i] = (int32_t)((float16_t *)origin_index)[i];
        }
        break;
#endif
      case kNumberTypeBool:
        for (int i = 0; i < index_num; i++) {
          index[i] = (int32_t)((bool *)origin_index)[i];
        }
        break;
      default:
        return NNACL_ERR;
    }
  } else {
    gather->index = (int32_t *)origin_index;
  }
  return NNACL_OK;
}

int gather_do_compute(void *self, int task_id, float lhs_scale, float rhs_scale) {
  if (self == NULL) {
    return NNACL_ERR;
  }
  GatherStru *gather = (GatherStru *)self;
  const void *in = gather->base.in[FIRST_INPUT].data_;
  void *out = gather->base.out[FIRST_INPUT].data_;
  GatherParameter *param = (GatherParameter *)gather->base.param;
  int ret = GatherOpt(in, out, gather->index, gather->index_num, gather->limit, param->byte_inner_,
                      param->gather_block_boundary_ + task_id);
  return ret;
}

int gather_compute(struct KernelBase *self) {
  GatherStru *gather = (GatherStru *)self;
  GatherParameter *param = (GatherParameter *)gather->base.param;
  if (param->block_num_ == 0) {
    return NNACL_OK;
  }
  if (gather->base.in[FIRST_INPUT].data_ == NULL || gather->base.out[FIRST_INPUT].data_ == NULL) {
    return NNACL_NULL_PTR;
  }
  bool is_int_index = gather->base.in[SECOND_INPUT].data_type_ == kNumberTypeInt32;
  int ret = gather_to_int_index(gather, is_int_index);
  MS_CHECK_TRUE_RET(ret == NNACL_OK, NNACL_ERR);
  ret = self->env->parallelLaunch(self->env->threadPool, gather_do_compute, self, param->block_num_);
  if (!is_int_index) {
    gather->base.env->free(gather->base.env->allocator, gather->index);
    gather->index = NULL;
  }
  return ret;
}

KernelBase *CreateGather(OpParameter *param, TensorC *in, size_t insize, TensorC *out, size_t outsize) {
  GatherStru *gather = (GatherStru *)malloc(sizeof(GatherStru));
  gather->base.param = param;
  gather->base.in = in;
  gather->base.insize = insize;
  gather->base.out = out;
  gather->base.outsize = outsize;
  gather->base.env = GetExecEnv();
  gather->base.prepare = gather_prepare;
  gather->base.resize = gather_resize;
  gather->base.release = gather_release;
  gather->base.compute = gather_compute;
  return (KernelBase *)gather;
}

REG_KERNEL_CREATOR(PrimType_Gather, Format_NHWC, kNumberTypeFloat32, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NHWC, kNumberTypeInt32, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NHWC, kNumberTypeFloat16, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NHWC, kNumberTypeBool, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NCHW, kNumberTypeFloat32, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NCHW, kNumberTypeInt32, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NCHW, kNumberTypeFloat16, CreateGather);
REG_KERNEL_CREATOR(PrimType_Gather, Format_NCHW, kNumberTypeBool, CreateGather);
