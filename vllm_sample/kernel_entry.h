/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef VLLM_NPU_OPS_KERNEL_ENTRY_H
#define VLLM_NPU_OPS_KERNEL_ENTRY_H

#define ACLCHECK(ret)                                                                    \
  do {                                                                                   \
    if ((ret) != ACL_SUCCESS) {                                                          \
      printf("acl interface return err %s:%d, retcode: %d \n", __FILE__, __LINE__, ret); \
      return ret;                                                                        \
    }                                                                                    \
  } while (0)

#define HCCLCHECK(ret)                                                                    \
  do {                                                                                    \
    if ((ret) != HCCL_SUCCESS) {                                                          \
      printf("hccl interface return err %s:%d, retcode: %d \n", __FILE__, __LINE__, ret); \
      return ret;                                                                         \
    }                                                                                     \
  } while (0)

extern void AdvStepFlashKernelEntry(uint32_t blockDims, void *l2ctrl, void *aclStream, uint8_t *sampledTokenIds,
                                    uint8_t *blockTables, uint8_t *seqLensInput, uint8_t *inputTokens,
                                    uint8_t *inputPositions, uint8_t *seqLensOut, uint8_t *slotMapping,
                                    int32_t num_seqs, int32_t block_size, int32_t block_tables_stride);

#endif  // VLLM_NPU_OPS_KERNEL_ENTRY_H
