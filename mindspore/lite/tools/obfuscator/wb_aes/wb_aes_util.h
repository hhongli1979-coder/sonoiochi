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

#ifndef WB_AES_UTIL_H_
#define WB_AES_UTIL_H_

#include <stdio.h>
#include <string.h>
#include <iostream>
#include "securec/include/securec.h"

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

extern unsigned char initKeyMaterial[];

#define TB(r, col, row, i) tb[(r) << (s + 4) | (col) << (s + 2) | (row) << s | (i)]
/*
 * 64-bit integer manipulation macros (little endian)
 */
#define GET_UINT64_LE(n, b, i)                                                                                 \
  do {                                                                                                         \
    (n) = ((u64)(b)[(i)]) | ((u64)(b)[(i) + 1] << 16) | ((u64)(b)[(i) + 2] << 32) | ((u64)(b)[(i) + 3] << 48); \
  } while (0)

#define PUT_UINT64_LE(n, b, i)       \
  do {                               \
    (b)[(i)] = (u16)((n));           \
    (b)[(i) + 1] = (u16)((n) >> 16); \
    (b)[(i) + 2] = (u16)((n) >> 32); \
    (b)[(i) + 3] = (u16)((n) >> 48); \
  } while (0)

#define PUT_UINT64_BYTE_LE(n, b, i) \
  do {                              \
    (b)[(i)] = (u8)((n));           \
    (b)[(i) + 1] = (u8)((n) >> 8);  \
    (b)[(i) + 2] = (u8)((n) >> 16); \
    (b)[(i) + 3] = (u8)((n) >> 24); \
    (b)[(i) + 4] = (u8)((n) >> 32); \
    (b)[(i) + 5] = (u8)((n) >> 40); \
    (b)[(i) + 6] = (u8)((n) >> 48); \
    (b)[(i) + 7] = (u8)((n) >> 56); \
  } while (0)

// wb_aes_ctx
typedef struct {
  u8 NR;       // number of rounds
  u8 expsize;  // expansion size
  u64 *table;  // pre-computation table
  u8 mac[8];   // message authentication code
} wb_aes_ctx;

#ifdef __cplusplus
extern "C" {
#endif

u16 ROTL(u16 x, int n, int m);
void xor_block_128(u8 *tar, const u8 *src);
void xor_block(u8 *tar, const u8 *src, u32 len);
int getFileSize(const char *strFileName);
// wb_aes_ctx_new
wb_aes_ctx *wb_aes_ctx_new();
// wb_aes_ctx_release
void wb_aes_ctx_release(wb_aes_ctx *ptr);
// load key table from file
int wb_aes_load_table(wb_aes_ctx *ptr, const char *filename);

int wb_aes_load_table_from_memory(wb_aes_ctx *ptr, const unsigned char *input_buf, int buf_size);

#ifdef __cplusplus
}
#endif

#endif /* WB_AES_UTIL_H_ */
