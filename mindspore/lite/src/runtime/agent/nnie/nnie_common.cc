/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#include "src/runtime/agent/nnie/nnie_common.h"
#include "src/runtime/agent/nnie/nnie_print.h"
#include "mpi_nnie.h"
#include "hi_type.h"
#include "src/common/log_adapter.h"
#include "src/runtime/agent/nnie/nnie_memory.h"
#include "src/common/utils.h"

namespace mindspore::lite {
static void NnieParamRelease(NnieParam *nnie_param) {
  if (nnie_param == nullptr) {
    return;
  }

  if (0 != nnie_param->task_buf_.u64PhyAddr && 0 != nnie_param->task_buf_.u64VirAddr) {
    NNIE_MEM_FREE(nnie_param->task_buf_.u64PhyAddr, nnie_param->task_buf_.u64VirAddr);
    nnie_param->task_buf_.u64PhyAddr = 0;
    nnie_param->task_buf_.u64VirAddr = 0;
  }

  if (0 != nnie_param->step_buf_.u64PhyAddr && 0 != nnie_param->step_buf_.u64VirAddr) {
    NNIE_MEM_FREE(nnie_param->step_buf_.u64PhyAddr, nnie_param->step_buf_.u64VirAddr);
    nnie_param->step_buf_.u64PhyAddr = 0;
    nnie_param->step_buf_.u64VirAddr = 0;
  }
}

static void FillForwardInfo(NnieCfg *nnie_cfg, NnieParam *nnie_param) {
  HI_U32 i = 0, j = 0;
  HI_U32 num = 0;

  for (i = 0; i < nnie_param->model_->u32NetSegNum; i++) {
    if (SVP_NNIE_NET_TYPE_ROI == nnie_param->model_->astSeg[i].enNetType) {
      nnie_param->forward_with_bbox_ctrl_[i].enNnieId = nnie_cfg->nnie_core_id_[i];
      nnie_param->forward_with_bbox_ctrl_[i].u32SrcNum = nnie_param->model_->astSeg[i].u16SrcNum;
      nnie_param->forward_with_bbox_ctrl_[i].u32DstNum = nnie_param->model_->astSeg[i].u16DstNum;
      nnie_param->forward_with_bbox_ctrl_[i].u32ProposalNum = 1;
      nnie_param->forward_with_bbox_ctrl_[i].u32NetSegId = i;
    } else if (SVP_NNIE_NET_TYPE_CNN == nnie_param->model_->astSeg[i].enNetType ||
               SVP_NNIE_NET_TYPE_RECURRENT == nnie_param->model_->astSeg[i].enNetType) {
      nnie_param->forward_ctrl_[i].enNnieId = nnie_cfg->nnie_core_id_[i];
      nnie_param->forward_ctrl_[i].u32SrcNum = nnie_param->model_->astSeg[i].u16SrcNum;
      nnie_param->forward_ctrl_[i].u32DstNum = nnie_param->model_->astSeg[i].u16DstNum;
      nnie_param->forward_ctrl_[i].u32NetSegId = i;
    }

    for (j = 0; j < nnie_param->model_->astSeg[i].u16SrcNum; j++) {
      if (SVP_BLOB_TYPE_SEQ_S32 == nnie_param->model_->astSeg[i].astSrcNode[j].enType) {
        nnie_param->seg_data_[i].src_[j].enType = nnie_param->model_->astSeg[i].astSrcNode[j].enType;
        nnie_param->seg_data_[i].src_[j].unShape.stSeq.u32Dim =
          nnie_param->model_->astSeg[i].astSrcNode[j].unShape.u32Dim;
        nnie_param->seg_data_[i].src_[j].u32Num = nnie_cfg->max_input_num_;
        nnie_param->seg_data_[i].src_[j].unShape.stSeq.u64VirAddrStep =
          nnie_cfg->step_vir_addr_[i * NNIE_EACH_SEG_STEP_ADDR_NUM];
      } else {
        nnie_param->seg_data_[i].src_[j].enType = nnie_param->model_->astSeg[i].astSrcNode[j].enType;
        nnie_param->seg_data_[i].src_[j].unShape.stWhc.u32Chn =
          nnie_param->model_->astSeg[i].astSrcNode[j].unShape.stWhc.u32Chn;
        nnie_param->seg_data_[i].src_[j].unShape.stWhc.u32Height =
          nnie_param->model_->astSeg[i].astSrcNode[j].unShape.stWhc.u32Height;
        nnie_param->seg_data_[i].src_[j].unShape.stWhc.u32Width =
          nnie_param->model_->astSeg[i].astSrcNode[j].unShape.stWhc.u32Width;
        nnie_param->seg_data_[i].src_[j].u32Num = nnie_cfg->max_input_num_;
      }
    }

    if (SVP_NNIE_NET_TYPE_ROI == nnie_param->model_->astSeg[i].enNetType) {
      num = nnie_cfg->max_roi_num_ * nnie_cfg->max_input_num_;
    } else {
      num = nnie_cfg->max_input_num_;
    }

    for (j = 0; j < nnie_param->model_->astSeg[i].u16DstNum; j++) {
      if (SVP_BLOB_TYPE_SEQ_S32 == nnie_param->model_->astSeg[i].astDstNode[j].enType) {
        nnie_param->seg_data_[i].dst_[j].enType = nnie_param->model_->astSeg[i].astDstNode[j].enType;
        nnie_param->seg_data_[i].dst_[j].unShape.stSeq.u32Dim =
          nnie_param->model_->astSeg[i].astDstNode[j].unShape.u32Dim;
        nnie_param->seg_data_[i].dst_[j].u32Num = num;
        nnie_param->seg_data_[i].dst_[j].unShape.stSeq.u64VirAddrStep =
          nnie_cfg->step_vir_addr_[i * NNIE_EACH_SEG_STEP_ADDR_NUM + 1];
      } else {
        nnie_param->seg_data_[i].dst_[j].enType = nnie_param->model_->astSeg[i].astDstNode[j].enType;
        nnie_param->seg_data_[i].dst_[j].unShape.stWhc.u32Chn =
          nnie_param->model_->astSeg[i].astDstNode[j].unShape.stWhc.u32Chn;
        nnie_param->seg_data_[i].dst_[j].unShape.stWhc.u32Height =
          nnie_param->model_->astSeg[i].astDstNode[j].unShape.stWhc.u32Height;
        nnie_param->seg_data_[i].dst_[j].unShape.stWhc.u32Width =
          nnie_param->model_->astSeg[i].astDstNode[j].unShape.stWhc.u32Width;
        nnie_param->seg_data_[i].dst_[j].u32Num = num;
      }
    }
  }
}

static void GetBlobMemSize(SVP_NNIE_NODE_S nnie_node[], HI_U32 node_num, HI_U32 total_step, SVP_BLOB_S blob[],
                           HI_U32 align32, HI_U32 *total_size, HI_U32 blob_size[]) {
  HI_U32 i = 0;
  HI_U32 size = 0;
  HI_U32 stride = 0;

  for (i = 0; i < node_num; i++) {
    if (SVP_BLOB_TYPE_S32 == nnie_node[i].enType || SVP_BLOB_TYPE_VEC_S32 == nnie_node[i].enType ||
        SVP_BLOB_TYPE_SEQ_S32 == nnie_node[i].enType) {
      size = sizeof(HI_U32);
    } else {
      size = sizeof(HI_U8);
    }
    if (SVP_BLOB_TYPE_SEQ_S32 == nnie_node[i].enType) {
      if (NNIE_ALIGN_16 == align32) {
        stride = NNIE_ALIGN16(nnie_node[i].unShape.u32Dim * size);
      } else {
        stride = NNIE_ALIGN32(nnie_node[i].unShape.u32Dim * size);
      }
      blob_size[i] = total_step * stride;
    } else {
      if (NNIE_ALIGN_16 == align32) {
        stride = NNIE_ALIGN16(nnie_node[i].unShape.stWhc.u32Width * size);
      } else {
        stride = NNIE_ALIGN32(nnie_node[i].unShape.stWhc.u32Width * size);
      }
      blob_size[i] = blob[i].u32Num * stride * nnie_node[i].unShape.stWhc.u32Height * nnie_node[i].unShape.stWhc.u32Chn;
    }
    *total_size += blob_size[i];
    blob[i].u32Stride = stride;
  }
}

static int GetTaskAndBlobBufSize(NnieCfg *nnie_cfg, NnieParam *nnie_param, HI_U32 *total_task_buf_size,
                                 HI_U32 *tmp_buf_size, NnieBlobSize blob_size[], HI_U32 *total_size) {
  HI_S32 ret = HI_SUCCESS;
  HI_U32 i = 0, j = 0;
  HI_U32 total_step = 0;

  ret = HI_MPI_SVP_NNIE_GetTskBufSize(nnie_cfg->max_input_num_, nnie_cfg->max_roi_num_, nnie_param->model_,
                                      nnie_param->task_buf_size_, nnie_param->model_->u32NetSegNum);
  if (HI_SUCCESS != ret) {
    MS_LOG(ERROR) << "HI_MPI_SVP_NNIE_GetTskBufSize";
    return RET_ERROR;
  }

  *total_task_buf_size = 0;
  for (i = 0; i < nnie_param->model_->u32NetSegNum; i++) {
    *total_task_buf_size += nnie_param->task_buf_size_[i];
  }

  *tmp_buf_size = nnie_param->model_->u32TmpBufSize;
  *total_size += *total_task_buf_size + *tmp_buf_size;

  for (i = 0; i < nnie_param->model_->u32NetSegNum; i++) {
    if (SVP_NNIE_NET_TYPE_RECURRENT == nnie_param->model_->astSeg[i].enNetType) {
      for (j = 0; j < nnie_param->seg_data_[i].src_[0].u32Num; j++) {
        total_step += *((HI_S32 *)(HI_UL)nnie_param->seg_data_[i].src_[0].unShape.stSeq.u64VirAddrStep + j);
      }
    }
    GetBlobMemSize(&(nnie_param->model_->astSeg[i].astSrcNode[0]), nnie_param->model_->astSeg[i].u16SrcNum, total_step,
                   &(nnie_param->seg_data_[i].src_[0]), NNIE_ALIGN_16, total_size, &(blob_size[i].src_size_[0]));

    GetBlobMemSize(&(nnie_param->model_->astSeg[i].astDstNode[0]), nnie_param->model_->astSeg[i].u16DstNum, total_step,
                   &(nnie_param->seg_data_[i].dst_[0]), NNIE_ALIGN_16, total_size, &(blob_size[i].dst_size_[0]));
  }
  return RET_OK;
}

static int NnieParamInit(NnieCfg *nnie_cfg, NnieParam *nnie_param) {
  HI_U32 i = 0, j = 0;
  HI_U32 total_size = 0;
  HI_U32 total_task_buf_size = 0;
  HI_U32 tmp_buf_size_ = 0;
  HI_S32 ret = HI_SUCCESS;
  HI_U32 off_set = 0;
  HI_U64 phy_addr = 0;
  HI_U8 *vir_addr = NULL;
  NnieBlobSize blob_size[SVP_NNIE_MAX_NET_SEG_NUM] = {0};

  FillForwardInfo(nnie_cfg, nnie_param);

  ret = GetTaskAndBlobBufSize(nnie_cfg, nnie_param, &total_task_buf_size, &tmp_buf_size_, blob_size, &total_size);
  if (HI_SUCCESS != ret) {
    MS_LOG(ERROR) << "Error,Malloc memory failed! " << ret;
    return RET_ERROR;
  }

  ret = NnieMemMallocCached((HI_CHAR *)"NNIE_NNIE_TASK", NULL, (HI_U64 *)&phy_addr, (void **)&vir_addr, total_size);
  if (HI_SUCCESS != ret) {
    MS_LOG(ERROR) << "Error,Malloc memory failed! " << ret;
    return RET_ERROR;
  }
  memset(vir_addr, 0, total_size);
  NnieMemFlushCache(phy_addr, (void *)vir_addr, total_size);

  nnie_param->task_buf_.u32Size = total_task_buf_size;
  nnie_param->task_buf_.u64PhyAddr = phy_addr;
  nnie_param->task_buf_.u64VirAddr = (HI_U64)(HI_UL)vir_addr;

  nnie_param->tmp_buf_.u32Size = tmp_buf_size_;
  nnie_param->tmp_buf_.u64PhyAddr = phy_addr + total_task_buf_size;
  nnie_param->tmp_buf_.u64VirAddr = (HI_U64)(HI_UL)vir_addr + total_task_buf_size;

  for (i = 0; i < nnie_param->model_->u32NetSegNum; i++) {
    if (SVP_NNIE_NET_TYPE_ROI == nnie_param->model_->astSeg[i].enNetType) {
      nnie_param->forward_with_bbox_ctrl_[i].stTmpBuf = nnie_param->tmp_buf_;
      nnie_param->forward_with_bbox_ctrl_[i].stTskBuf.u64PhyAddr = nnie_param->task_buf_.u64PhyAddr + off_set;
      nnie_param->forward_with_bbox_ctrl_[i].stTskBuf.u64VirAddr = nnie_param->task_buf_.u64VirAddr + off_set;
      nnie_param->forward_with_bbox_ctrl_[i].stTskBuf.u32Size = nnie_param->task_buf_size_[i];
    } else if (SVP_NNIE_NET_TYPE_CNN == nnie_param->model_->astSeg[i].enNetType ||
               SVP_NNIE_NET_TYPE_RECURRENT == nnie_param->model_->astSeg[i].enNetType) {
      nnie_param->forward_ctrl_[i].stTmpBuf = nnie_param->tmp_buf_;
      nnie_param->forward_ctrl_[i].stTskBuf.u64PhyAddr = nnie_param->task_buf_.u64PhyAddr + off_set;
      nnie_param->forward_ctrl_[i].stTskBuf.u64VirAddr = nnie_param->task_buf_.u64VirAddr + off_set;
      nnie_param->forward_ctrl_[i].stTskBuf.u32Size = nnie_param->task_buf_size_[i];
    }
    off_set += nnie_param->task_buf_size_[i];
  }

  phy_addr = phy_addr + total_task_buf_size + tmp_buf_size_;
  vir_addr = vir_addr + total_task_buf_size + tmp_buf_size_;
  for (i = 0; i < nnie_param->model_->u32NetSegNum; i++) {
    for (j = 0; j < nnie_param->model_->astSeg[i].u16SrcNum; j++) {
      if (j != 0) {
        phy_addr += blob_size[i].src_size_[j - 1];
        vir_addr += blob_size[i].src_size_[j - 1];
      }
      nnie_param->seg_data_[i].src_[j].u64PhyAddr = phy_addr;
      nnie_param->seg_data_[i].src_[j].u64VirAddr = (HI_U64)(HI_UL)vir_addr;
    }
    phy_addr += blob_size[i].src_size_[j - 1];
    vir_addr += blob_size[i].src_size_[j - 1];

    for (j = 0; j < nnie_param->model_->astSeg[i].u16DstNum; j++) {
      if (j != 0) {
        phy_addr += blob_size[i].dst_size_[j - 1];
        vir_addr += blob_size[i].dst_size_[j - 1];
      }
      nnie_param->seg_data_[i].dst_[j].u64PhyAddr = phy_addr;
      nnie_param->seg_data_[i].dst_[j].u64VirAddr = (HI_U64)(HI_UL)vir_addr;
    }
    phy_addr += blob_size[i].dst_size_[j - 1];
    vir_addr += blob_size[i].dst_size_[j - 1];
  }
  return RET_OK;
}

static int NnieLoadModel(char *model_buf, int size, NnieModel *nnie_model) {
  HI_S32 ret = HI_INVALID_VALUE;
  HI_U64 phy_addr = 0;
  HI_U8 *vir_addr = NULL;
  ret = NnieMemMalloc((HI_CHAR *)"NNIE_NNIE_MODEL", NULL, (HI_U64 *)&phy_addr, (void **)&vir_addr, size);
  if (HI_SUCCESS != ret) {
    MS_LOG(ERROR) << "Error,Malloc memory failed! " << ret;
    return RET_ERROR;
  }
  nnie_model->model_buf_.u32Size = (HI_U32)size;
  nnie_model->model_buf_.u64PhyAddr = phy_addr;
  nnie_model->model_buf_.u64VirAddr = (HI_U64)(HI_UL)vir_addr;
  memcpy(vir_addr, model_buf, size);
  ret = HI_MPI_SVP_NNIE_LoadModel(&nnie_model->model_buf_, &nnie_model->model_);
  if (HI_SUCCESS != ret) {
    NNIE_MEM_FREE(nnie_model->model_buf_.u64PhyAddr, nnie_model->model_buf_.u64VirAddr);
    nnie_model->model_buf_.u32Size = 0;
    MS_LOG(ERROR) << "HI_MPI_SVP_NNIE_LoadModel failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

static void NnieUnloadModel(NnieModel *nnie_model) {
  if (nnie_model == nullptr) {
    return;
  }

  if (0 != nnie_model->model_buf_.u64PhyAddr && 0 != nnie_model->model_buf_.u64VirAddr) {
    NNIE_MEM_FREE(nnie_model->model_buf_.u64PhyAddr, nnie_model->model_buf_.u64VirAddr);
    nnie_model->model_buf_.u64PhyAddr = 0;
    nnie_model->model_buf_.u64VirAddr = 0;
  }
}

static int NnieForward(NnieParam *nnie_param, NnieDataIndex *input_data_idx, HI_BOOL instant) {
  HI_S32 ret = HI_SUCCESS;
  HI_U32 i = 0, j = 0;
  HI_BOOL finish = HI_FALSE;
  SVP_NNIE_HANDLE svp_nnie_handle = 0;
  HI_U32 total_step_num = 0;
  SVP_NNIE_FORWARD_CTRL_S *forward_handle = &nnie_param->forward_ctrl_[input_data_idx->seg_idx_];
  NnieSegData *seg_data = &nnie_param->seg_data_[input_data_idx->seg_idx_];

  NnieMemFlushCache(forward_handle->stTskBuf.u64PhyAddr,
                    NNIE_CONVERT_64BIT_ADDR(HI_VOID, forward_handle->stTskBuf.u64VirAddr),
                    forward_handle->stTskBuf.u32Size);

  for (i = 0; i < forward_handle->u32DstNum; i++) {
    if (SVP_BLOB_TYPE_SEQ_S32 == seg_data->dst_[i].enType) {
      for (j = 0; j < seg_data->dst_[i].u32Num; j++) {
        total_step_num += *(NNIE_CONVERT_64BIT_ADDR(HI_U32, seg_data->dst_[i].unShape.stSeq.u64VirAddrStep) + j);
      }
      NnieMemFlushCache(seg_data->dst_[i].u64PhyAddr, NNIE_CONVERT_64BIT_ADDR(HI_VOID, seg_data->dst_[i].u64VirAddr),
                        total_step_num * seg_data->dst_[i].u32Stride);

    } else {
      NnieMemFlushCache(seg_data->dst_[i].u64PhyAddr, NNIE_CONVERT_64BIT_ADDR(HI_VOID, seg_data->dst_[i].u64VirAddr),
                        seg_data->dst_[i].u32Num * seg_data->dst_[i].unShape.stWhc.u32Chn *
                          seg_data->dst_[i].unShape.stWhc.u32Height * seg_data->dst_[i].u32Stride);
    }
  }

  ret = HI_MPI_SVP_NNIE_Forward(&svp_nnie_handle, seg_data->src_, nnie_param->model_, seg_data->dst_, forward_handle,
                                instant);
  if (HI_SUCCESS != ret) {
    MS_LOG(ERROR) << "HI_MPI_SVP_NNIE_Forward failed!";
    return RET_ERROR;
  }

  if (instant) {
    while (HI_ERR_SVP_NNIE_QUERY_TIMEOUT ==
           (ret = HI_MPI_SVP_NNIE_Query(forward_handle->enNnieId, svp_nnie_handle, &finish, HI_TRUE))) {
      usleep(100);
    }
  }

  total_step_num = 0;
  for (i = 0; i < forward_handle->u32DstNum; i++) {
    if (SVP_BLOB_TYPE_SEQ_S32 == seg_data->dst_[i].enType) {
      for (j = 0; j < seg_data->dst_[i].u32Num; j++) {
        total_step_num += *(NNIE_CONVERT_64BIT_ADDR(HI_U32, seg_data->dst_[i].unShape.stSeq.u64VirAddrStep) + j);
      }
      NnieMemFlushCache(seg_data->dst_[i].u64PhyAddr, NNIE_CONVERT_64BIT_ADDR(HI_VOID, seg_data->dst_[i].u64VirAddr),
                        total_step_num * seg_data->dst_[i].u32Stride);

    } else {
      NnieMemFlushCache(seg_data->dst_[i].u64PhyAddr, NNIE_CONVERT_64BIT_ADDR(HI_VOID, seg_data->dst_[i].u64VirAddr),
                        seg_data->dst_[i].u32Num * seg_data->dst_[i].unShape.stWhc.u32Chn *
                          seg_data->dst_[i].unShape.stWhc.u32Height * seg_data->dst_[i].u32Stride);
    }
  }

  return RET_OK;
}

static int NnieFillSrcData(NnieCfg *nnie_cfg, NnieParam *nnie_param, NnieDataIndex *input_data_idx, int *shape,
                           int size) {
  HI_U32 i = 0, j = 0, n = 0;
  HI_U32 height = 0, width = 0, channel = 0, stride = 0, dim = 0;
  HI_U8 *input_addr_u8 = NULL;
  HI_S32 *input_addr_s32 = NULL;
  HI_U32 *step_addr_u32 = NULL;
  HI_FLOAT *float_src_data = NULL;
  HI_U8 *u8_src_data = NULL;
  HI_U32 total_step_num = 0;
  HI_U32 input_size = 1;
  SVP_SRC_BLOB_S *blob = &nnie_param->seg_data_[input_data_idx->seg_idx_].src_[input_data_idx->node_idx_];
  for (n = 0; n < (HI_U32)size; n++) {
    input_size *= shape[n];
  }
  input_addr_u8 = NNIE_CONVERT_64BIT_ADDR(HI_U8, blob->u64VirAddr);
  input_addr_s32 = NNIE_CONVERT_64BIT_ADDR(HI_S32, blob->u64VirAddr);
  float_src_data = reinterpret_cast<float *>(nnie_cfg->data_ptr_);
  u8_src_data = reinterpret_cast<unsigned char *>(nnie_cfg->data_ptr_);
  if (SVP_BLOB_TYPE_SEQ_S32 == blob->enType) {
    step_addr_u32 = NNIE_CONVERT_64BIT_ADDR(HI_U32, blob->unShape.stSeq.u64VirAddrStep);
    dim = blob->unShape.stSeq.u32Dim;
    stride = blob->u32Stride;

    for (n = 0; n < blob->u32Num; n++) {
      total_step_num += *(step_addr_u32 + n);
    }

    if (input_size != total_step_num * dim) {
      MS_LOG(ERROR) << "input shape error";
      return RET_ERROR;
    }
    for (n = 0; n < blob->u32Num; n++) {
      for (i = 0; i < *(step_addr_u32 + n); i++) {
        for (j = 0; j < dim; j++) {
          input_addr_s32[j] = (float_src_data[j] * NNIE_QUANT_BASE);
        }
        input_addr_u8 += stride;
        input_addr_s32 = (HI_S32 *)input_addr_u8;
        float_src_data += dim;
      }
    }
    NnieMemFlushCache(blob->u64PhyAddr, NNIE_CONVERT_64BIT_ADDR(HI_VOID, blob->u64VirAddr), total_step_num * stride);
  } else {
    height = blob->unShape.stWhc.u32Height;
    width = blob->unShape.stWhc.u32Width;
    channel = blob->unShape.stWhc.u32Chn;
    stride = blob->u32Stride;
    if (SVP_BLOB_TYPE_YVU420SP == blob->enType) {
      if (input_size != ((HI_U32)(channel * height / 2)) * width * blob->u32Num) {
        MS_LOG(ERROR) << "input shape.";
        return RET_ERROR;
      }
      for (n = 0; n < blob->u32Num; n++) {
        for (i = 0; i < channel * height / 2; i++) {
          for (j = 0; j < width; j++) {
            input_addr_u8[j] = u8_src_data[j];
          }
          input_addr_u8 += stride;
          u8_src_data += width;
        }
      }
    } else if (SVP_BLOB_TYPE_YVU422SP == blob->enType) {
      if (input_size != height * 2 * width * blob->u32Num) {
        MS_LOG(ERROR) << "input shape.";
        return RET_ERROR;
      }
      for (n = 0; n < blob->u32Num; n++) {
        for (i = 0; i < height * 2; i++) {
          for (j = 0; j < width; j++) {
            input_addr_u8[j] = u8_src_data[j];
          }
          input_addr_u8 += stride;
          u8_src_data += width;
        }
      }
    } else {
      if (input_size != height * channel * width * blob->u32Num) {
        MS_LOG(ERROR) << "input shape.";
        return RET_ERROR;
      }
      if (SVP_BLOB_TYPE_U8 == blob->enType) {
        for (n = 0; n < blob->u32Num; n++) {
          for (i = 0; i < channel * height; i++) {
            for (j = 0; j < width; j++) {
              input_addr_u8[j] = u8_src_data[j];
            }
            input_addr_u8 += stride;
            u8_src_data += width;
          }
        }
      } else {
        for (n = 0; n < blob->u32Num; n++) {
          for (i = 0; i < channel * height; i++) {
            for (j = 0; j < width; j++) {
              input_addr_s32[j] = (float_src_data[j] * NNIE_QUANT_BASE);
            }
            input_addr_u8 += stride;
            input_addr_s32 = (HI_S32 *)input_addr_u8;
            float_src_data += width;
          }
        }
      }
    }
    NnieMemFlushCache(blob->u64PhyAddr, NNIE_CONVERT_64BIT_ADDR(HI_VOID, blob->u64VirAddr),
                      blob->u32Num * channel * height * stride);
  }

  return RET_OK;
}

static int NnieGetDstData(NnieCfg *nnie_cfg, NnieParam *nnie_param, NnieDataIndex *input_data_idx, int *shape,
                          int size) {
  HI_U32 i = 0, j = 0, n = 0;
  HI_U32 height = 0, width = 0, channel = 0, stride = 0, dim = 0;
  HI_U8 *output_addr_u8 = NULL;
  HI_S32 *output_addr_s32 = NULL;
  HI_U32 *step_addr_u32 = NULL;
  HI_FLOAT *float_dst_data = NULL;
  HI_U32 total_step_num = 0;
  HI_U32 input_num = 1;
  SVP_SRC_BLOB_S *blob = &nnie_param->seg_data_[input_data_idx->seg_idx_ - 1].dst_[input_data_idx->node_idx_];
  for (n = 0; n < (HI_U32)size; n++) {
    input_num *= shape[n];
  }

  if (SVP_BLOB_TYPE_U8 <= blob->enType && SVP_BLOB_TYPE_YVU422SP >= blob->enType) {
    MS_LOG(ERROR) << "Nnie output type error.";
    return RET_ERROR;
  }

  output_addr_u8 = NNIE_CONVERT_64BIT_ADDR(HI_U8, blob->u64VirAddr);
  output_addr_s32 = NNIE_CONVERT_64BIT_ADDR(HI_S32, blob->u64VirAddr);
  float_dst_data = reinterpret_cast<float *>(nnie_cfg->data_ptr_);

  if (SVP_BLOB_TYPE_SEQ_S32 == blob->enType) {
    dim = blob->unShape.stSeq.u32Dim;
    stride = blob->u32Stride;
    step_addr_u32 = NNIE_CONVERT_64BIT_ADDR(HI_U32, blob->unShape.stSeq.u64VirAddrStep);

    for (n = 0; n < blob->u32Num; n++) {
      total_step_num += *(step_addr_u32 + n);
    }
    if (input_num != total_step_num * dim) {
      MS_LOG(ERROR) << "input shape.";
      return RET_ERROR;
    }
    for (n = 0; n < blob->u32Num; n++) {
      for (i = 0; i < *(step_addr_u32 + n); i++) {
        for (j = 0; j < dim; j++) {
          float_dst_data[j] = (HI_FLOAT)output_addr_s32[j] / NNIE_QUANT_BASE;
        }
        output_addr_u8 += stride;
        output_addr_s32 = (HI_S32 *)output_addr_u8;
        float_dst_data += dim;
      }
    }
  } else {
    height = blob->unShape.stWhc.u32Height;
    width = blob->unShape.stWhc.u32Width;
    channel = blob->unShape.stWhc.u32Chn;
    stride = blob->u32Stride;
    if (input_num != height * channel * width * blob->u32Num) {
      MS_LOG(ERROR) << "output shape diff:" << input_num << "<->" << height * channel * width * blob->u32Num;
      return RET_ERROR;
    }
    for (n = 0; n < blob->u32Num; n++) {
      for (i = 0; i < channel * height; i++) {
        for (j = 0; j < width; j++) {
          float_dst_data[j] = (HI_FLOAT)output_addr_s32[j] / NNIE_QUANT_BASE;
        }
        output_addr_u8 += stride;
        output_addr_s32 = (HI_S32 *)output_addr_u8;
        float_dst_data += width;
      }
    }
  }
  return RET_OK;
}

int NnieCommCreate(NnieRunCfg *nnie_run_cfg, char *model_buf, int size) {
  HI_U8 *vir_addr = NULL;
  HI_U32 seg_num = 0;
  HI_U32 step = 0;
  HI_U32 off_set = 0;
  HI_U32 total_size = 0;
  HI_U32 i = 0, j = 0;
  HI_S32 ret = HI_SUCCESS;
  NnieModel *model = &nnie_run_cfg->model_;
  NnieParam *param = &nnie_run_cfg->param_;
  NnieCfg *cfg = &nnie_run_cfg->cfg_;

  cfg->max_input_num_ = 1;  // max input data num in each batch
  cfg->max_roi_num_ = 0;
  step = 20;  // time step
  for (i = 0; i < SVP_NNIE_MAX_NET_SEG_NUM; i++) {
    cfg->nnie_core_id_[i] = SVP_NNIE_ID_0;  // set NNIE core for 1-th Seg
  }

  ret = NnieLoadModel(model_buf, size, model);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NnieLoadModel failed!";
    return RET_ERROR;
  }

  if (model->model_.astSeg[0].enNetType == SVP_NNIE_NET_TYPE_RECURRENT) {
    seg_num = model->model_.u32NetSegNum;
    total_size = cfg->max_input_num_ * sizeof(HI_S32) * seg_num * 2;
    ret = NnieMemMalloc((HI_CHAR *)"SVP_NNIE_STEP", NULL, (HI_U64 *)&param->step_buf_.u64PhyAddr, (void **)&vir_addr,
                        total_size);
    if (HI_SUCCESS != ret) {
      MS_LOG(ERROR) << "Malloc memory failed!";
      return RET_ERROR;
    }

    param->step_buf_.u64VirAddr = (HI_U64)((HI_UL)vir_addr);
    for (i = 0; i < seg_num * NNIE_EACH_SEG_STEP_ADDR_NUM; i++) {
      cfg->step_vir_addr_[i] = param->step_buf_.u64VirAddr + i * cfg->max_input_num_ * sizeof(HI_S32);
    }

    for (i = 0; i < seg_num; i++) {
      off_set = i * NNIE_EACH_SEG_STEP_ADDR_NUM;
      for (j = 0; j < cfg->max_input_num_; j++) {
        *((HI_U32 *)((HI_UL)cfg->step_vir_addr_[off_set]) + j) = step;      // step of input x_t
        *((HI_U32 *)((HI_UL)cfg->step_vir_addr_[off_set + 1]) + j) = step;  // step of output h_t
      }
    }
  }
  param->model_ = &(model->model_);
  ret = NnieParamInit(cfg, param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NnieParamInit failed!";
    return RET_ERROR;
  }
  nnie_run_cfg->run_idx_.seg_idx_ = 0;
  return RET_OK;
}

void NnieCommDelete(NnieParam *pstNnieParamm, NnieModel *nnie_model) {
  NnieParamRelease(pstNnieParamm);
  NnieUnloadModel(nnie_model);
}

int NnieCommGetOutputData(NnieRunCfg *nnie_run_cfg, float *data, int *shape, int size, int id) {
  HI_U32 ret = 0;
  if (id >= nnie_run_cfg->param_.model_->astSeg[nnie_run_cfg->run_idx_.seg_idx_ - 1].u16DstNum) {
    MS_LOG(ERROR) << "output node index error";
    return RET_ERROR;
  }
  nnie_run_cfg->run_idx_.node_idx_ = id;
  nnie_run_cfg->cfg_.data_ptr_ = data;
  ret = NnieGetDstData(&nnie_run_cfg->cfg_, &nnie_run_cfg->param_, &nnie_run_cfg->run_idx_, shape, size);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NnieGetDstData failed!";
    return RET_ERROR;
  }
  return RET_OK;
}
int NnieCommFillData(NnieRunCfg *nnie_run_cfg, void *data, TypeId dtype, int *shape, int size, int id) {
  HI_U32 ret = 0;
  if (id >= nnie_run_cfg->param_.model_->astSeg[nnie_run_cfg->run_idx_.seg_idx_].u16SrcNum) {
    MS_LOG(ERROR) << "Nnie input node index error!";
    return RET_ERROR;
  }
  SVP_BLOB_TYPE_E src_type = nnie_run_cfg->param_.seg_data_[nnie_run_cfg->run_idx_.seg_idx_].src_[id].enType;
  if (SVP_BLOB_TYPE_U8 <= src_type && src_type <= SVP_BLOB_TYPE_YVU422SP) {
    if (!(dtype == kNumberTypeUInt8 || dtype == kNumberTypeInt8)) {
      MS_LOG(ERROR) << "Nnie input node type error!";
      return RET_ERROR;
    }
  } else {
    if (dtype != kNumberTypeFloat32) {
      MS_LOG(ERROR) << "Nnie input node type error!";
      return RET_ERROR;
    }
  }
  nnie_run_cfg->run_idx_.node_idx_ = id;
  nnie_run_cfg->cfg_.data_ptr_ = data;
  ret = NnieFillSrcData(&nnie_run_cfg->cfg_, &nnie_run_cfg->param_, &nnie_run_cfg->run_idx_, shape, size);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NnieFillSrcData failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

int NnieCommRun(NnieRunCfg *nnie_run_cfg) {
  HI_U32 segidx = nnie_run_cfg->run_idx_.seg_idx_;
  HI_U32 ret = 0;

  if (segidx >= nnie_run_cfg->param_.model_->u32NetSegNum) {
    MS_LOG(ERROR) << "seg num err!\n";
    return RET_ERROR;
  }
  // NniePrintReportResultInputSeg(&nnie_run_cfg->param_, segidx);
  nnie_run_cfg->run_idx_.node_idx_ = 0;
  ret = NnieForward(&nnie_run_cfg->param_, &nnie_run_cfg->run_idx_, HI_TRUE);
  if (HI_SUCCESS != ret) {
    MS_LOG(ERROR) << "NnieForward failed!";
    return RET_ERROR;
  }
  nnie_run_cfg->run_idx_.seg_idx_ = ++segidx;
  return RET_OK;
}

}  // namespace mindspore::lite