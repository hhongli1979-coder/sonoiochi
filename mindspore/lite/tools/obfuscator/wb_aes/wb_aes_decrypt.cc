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

#include "wb_const.h"
#include "wb_aes_decrypt.h"

#define WB_AES_BROUND(X, Y, r)                                                                                   \
  do {                                                                                                           \
    X##0 = TB(r, 0, 0, (Y##0) & vmask) ^ TB(r, 0, 1, (Y##3 >> 16) & vmask) ^ TB(r, 0, 2, (Y##2 >> 32) & vmask) ^ \
           TB(r, 0, 3, (Y##1 >> 48) & vmask);                                                                    \
                                                                                                                 \
    X##1 = TB(r, 1, 0, (Y##1) & vmask) ^ TB(r, 1, 1, (Y##0 >> 16) & vmask) ^ TB(r, 1, 2, (Y##3 >> 32) & vmask) ^ \
           TB(r, 1, 3, (Y##2 >> 48) & vmask);                                                                    \
                                                                                                                 \
    X##2 = TB(r, 2, 0, (Y##2) & vmask) ^ TB(r, 2, 1, (Y##1 >> 16) & vmask) ^ TB(r, 2, 2, (Y##0 >> 32) & vmask) ^ \
           TB(r, 2, 3, (Y##3 >> 48) & vmask);                                                                    \
                                                                                                                 \
    X##3 = TB(r, 3, 0, (Y##3) & vmask) ^ TB(r, 3, 1, (Y##2 >> 16) & vmask) ^ TB(r, 3, 2, (Y##1 >> 32) & vmask) ^ \
           TB(r, 3, 3, (Y##0 >> 48) & vmask);                                                                    \
  } while (0)

int wb_aes_decrypt(const wb_aes_ctx *ctx, const u8 *input, u8 *output) {
  int i;
  u64 X0, X1, X2, X3, Y0, Y1, Y2, Y3;
  u64 *tb = ctx->table;
  u8 s = ctx->expsize;
  u16 t16;

  if (s < 8 || s > 16 || tb == NULL || (ctx->NR != 10 && ctx->NR != 12 && ctx->NR != 14)) {
    return -1;
  }

  u16 vmask = (1 << s) - 1;

  // input transformation
  u16 temp[16];
  for (i = 0; i < 16; i++) {
    t16 = input[i];
    temp[i] = ROTL(t16, IN_ROT1 * i, s) ^ ROTL(t16, IN_ROT2 * i, s) ^ ROTL(t16, IN_ROT3 * i, s) ^ (i * IN_CONST);
  }

  // put transformed ciphertext into Xs
  GET_UINT64_LE(X0, temp, 0);
  GET_UINT64_LE(X1, temp, 4);
  GET_UINT64_LE(X2, temp, 8);
  GET_UINT64_LE(X3, temp, 12);

  // decryption
  WB_AES_BROUND(Y, X, 0);
  WB_AES_BROUND(X, Y, 1);
  WB_AES_BROUND(Y, X, 2);
  WB_AES_BROUND(X, Y, 3);
  WB_AES_BROUND(Y, X, 4);
  WB_AES_BROUND(X, Y, 5);
  WB_AES_BROUND(Y, X, 6);
  WB_AES_BROUND(X, Y, 7);
  WB_AES_BROUND(Y, X, 8);
  WB_AES_BROUND(X, Y, 9);
  if (ctx->NR > 10) {
    WB_AES_BROUND(Y, X, 10);
    WB_AES_BROUND(X, Y, 11);
  }
  if (ctx->NR > 12) {
    WB_AES_BROUND(Y, X, 12);
    WB_AES_BROUND(X, Y, 13);
  }

  // output transformation
  PUT_UINT64_LE(X0, temp, 0);
  PUT_UINT64_LE(X1, temp, 4);
  PUT_UINT64_LE(X2, temp, 8);
  PUT_UINT64_LE(X3, temp, 12);

  // output transformation should be here
  for (i = 0; i < 16; i++) {
    t16 = temp[i] & vmask;
    output[i] = ROTL(t16, OUT_ROT1 * i, s) ^ ROTL(t16, OUT_ROT2 * i, s) ^ ROTL(t16, OUT_ROT3 * i, s) ^ (i * OUT_CONST);
  }
  return 0;
}

int wb_aes_decrypt_self_test(const wb_aes_ctx *ctx) {
  int i;
  u8 iv[16] = {0};
  u8 buf[16];
  u8 mac[8];
  int count = ctx->NR * 16 * (1 << ctx->expsize);

  for (i = 0; i < count / 2; ++i) {
    PUT_UINT64_BYTE_LE(ctx->table[2 * i], buf, 0);
    PUT_UINT64_BYTE_LE(ctx->table[2 * i + 1], buf, 8);

    xor_block_128(buf, iv);
    wb_aes_decrypt(ctx, buf, iv);
  }
  memcpy_s(mac, 8, iv, 8);

  return memcmp(ctx->mac, mac, 8) == 0 ? 0 : -1;
}

int wb_aes_decrypt_cbc(const wb_aes_ctx *ctx, const u8 *iv, const u8 *input, u32 in_len, u8 *output, u32 *out_len) {
  // not accept input (ciphertext) length without length of multiples of 16 bytes
  if (in_len == 0 || (in_len % 16) != 0) return -1;
  u32 count = in_len / 16;

  u32 i, j;
  const u8 *ptr_in = input;
  u8 *ptr_out = output;
  u8 buf[16], temp[16];
  u8 pad;
  // cbc-decryption
  memcpy_s(buf, 16, iv, 16);
  for (i = 0; i < count; ++i) {
    if (i == count - 1) {
      if (wb_aes_decrypt(ctx, ptr_in, temp)) return -1;
      xor_block(temp, buf, 16);
      // check pkcs7 padding
      pad = temp[15];
      if (pad > 16) return -1;
      for (j = 1; j < pad; ++j) {
        if (temp[15 - j] != pad) return -1;
      }
      *out_len = in_len - pad;
      memcpy_s(ptr_out, 16 - pad, temp, 16 - pad);
    } else {
      if (wb_aes_decrypt(ctx, ptr_in, ptr_out)) return -1;
      xor_block(ptr_out, buf, 16);
    }
    memcpy_s(buf, 16, ptr_in, 16);

    ptr_in += 16;
    ptr_out += 16;
  }

  return 0;
}
