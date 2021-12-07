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

#ifndef WB_AES_ENCRYPT_H_
#define WB_AES_ENCRYPT_H_

#include"wb_aes_util.h"

#ifdef __cplusplus
extern "C" {
#endif

int wb_aes_encrypt(const wb_aes_ctx* ctx, const u8* input, u8* output);
int wb_aes_encrypt_self_test(const wb_aes_ctx* ctx);
int wb_aes_encrypt_cbc(const wb_aes_ctx* ctx, const u8* iv, const u8* input, u32 in_len, u8* output, u32* out_len);

#ifdef __cplusplus
}
#endif

#endif /* WB_AES_ENCRYPT_H_ */
