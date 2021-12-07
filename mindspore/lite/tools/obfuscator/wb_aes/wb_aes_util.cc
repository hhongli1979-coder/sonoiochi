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

#include <stdlib.h>
#include <string.h>
#include "wb_aes_util.h"

unsigned char initKeyMaterial[] = {
  0xA5, 0x91, 0x0D, 0x61,
  0xE0, 0x47, 0xC0, 0xCE,
  0x10, 0xFF, 0x04, 0xDF,
  0x4F, 0x75, 0x83, 0xCB
};

u16 ROTL(u16 x, int n, int m) {
  u16 vmask = (1 << m) - 1;
  int rot = n % m;
  u16 ret = x << rot | x >> (m - rot);
  return ret & vmask;
}

void xor_block_128(u8 *tar, const u8 *src) {
  u32 *T = (u32 *)tar;
  u32 *S = (u32 *)src;

  *T++ ^= *S++;
  *T++ ^= *S++;
  *T++ ^= *S++;
  *T++ ^= *S++;
}

void xor_block(u8 *tar, const u8 *src, u32 len) {
  u32 i;
  for (i = 0; i < len; ++i) {
    tar[i] ^= src[i];
  }
}

int getFileSize(const char *strFileName) {
  FILE *fp = fopen(strFileName, "r");
  if (fp == NULL) {
    return -1;
  }
  fseek(fp, 0L, SEEK_END);
  int size = ftell(fp);
  fclose(fp);
  return size;
}

// wb_aes_ctx_new
wb_aes_ctx *wb_aes_ctx_new() {
  wb_aes_ctx *ret = (wb_aes_ctx *)malloc(sizeof(wb_aes_ctx));
  ret->expsize = 0;
  ret->NR = 0;
  ret->table = NULL;
  return ret;
}
// wb_aes_ctx_release
void wb_aes_ctx_release(wb_aes_ctx *ptr) {
  if (ptr->table != NULL) {
    free(ptr->table);
  }
  free(ptr);
}

// load key table from file
int wb_aes_load_table(wb_aes_ctx *ptr, const char *filename) {
  if (ptr->table != NULL) {
    free(ptr->table);
    ptr->expsize = 0;
  }

  size_t count, rsize;
  u8 s;
  u32 i, j;
  u64 t64;
  u8 buffer[8];

  int file_size = getFileSize(filename);

  FILE *infile = fopen(filename, "rb");
  if (infile == NULL) {
    std::cout << "File not exist..." << std::endl;
    return -1;
  }

  // read expsize
  if (1 != fread(&s, 1, 1, infile)) {
    fclose(infile);
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }

  if (s < 8 || s > 16) {
    fclose(infile);
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }  // end of if ret->expsize is abnormal

  // read table data
  ptr->expsize = s;
  // calculate NR
  int cnt_one_round = s == 8 ? 4 * 16 << s : 8 * 16 << s;
  if ((file_size - 9) % cnt_one_round != 0) {
    fclose(infile);
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }
  int nr = (file_size - 9) / cnt_one_round;
  if (nr != 10 && nr != 12 && nr != 14) {
    fclose(infile);
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }
  ptr->NR = nr;

  count = nr * (16 << s);

  ptr->table = (u64 *)malloc(8 * count);
  for (i = 0; i < count; ++i) {
    if (s > 8) {
      rsize = fread(buffer, 1, 8, infile);
      if (rsize != 8) {
        fclose(infile);
        return -1;
      }
      t64 = 0;
      for (j = 0; j < 8; ++j) {
        t64 |= ((u64)buffer[j]) << (8 * j);
      }
      ptr->table[i] = t64;
    } else {
      rsize = fread(buffer, 1, 4, infile);
      if (rsize != 4) {
        fclose(infile);
        return -1;
      }
      t64 = 0;
      for (j = 0; j < 4; ++j) {
        t64 |= ((u64)buffer[j]) << (16 * j);
      }
      ptr->table[i] = t64;
    }
  }
  // read mac code
  if (8 != fread(ptr->mac, 1, 8, infile)) {
    fclose(infile);
    return -1;
  }

  fclose(infile);
  return 0;
}

// load key table from memory
int wb_aes_load_table_from_memory(wb_aes_ctx *ptr, const unsigned char *input_buf, int buf_size) {
  if (ptr->table != NULL) {
    free(ptr->table);
    ptr->expsize = 0;
  }

  size_t count;
  u8 s;
  u32 i, j;
  u64 t64;
  u8 buffer[8];

  int unread_size = buf_size;
  // read expsize
  if (unread_size < 1) {
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }
  s = *input_buf;
  input_buf += 1;
  unread_size -= 1;

  if (s < 8 || s > 16) {
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }  // end of if ret->expsize is abnormal

  // read table data
  ptr->expsize = s;
  // calculate NR
  int cnt_one_round = s == 8 ? 4 * 16 << s : 8 * 16 << s;
  if ((buf_size - 9) % cnt_one_round != 0) {
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }
  int nr = (buf_size - 9) / cnt_one_round;
  if (nr != 10 && nr != 12 && nr != 14) {
    std::cout << "Invalid file format..." << std::endl;
    return -1;
  }
  ptr->NR = nr;

  count = nr * (16 << s);

  ptr->table = (u64 *)malloc(8 * count);
  for (i = 0; i < count; ++i) {
    if (s > 8) {
      if (unread_size < 8) {
        return -1;
      }
      memcpy_s(buffer, 8, input_buf, 8);
      input_buf += 8;
      unread_size -= 8;

      t64 = 0;
      for (j = 0; j < 8; ++j) {
        t64 |= ((u64)buffer[j]) << (8 * j);
      }
      ptr->table[i] = t64;
    } else {
      if (unread_size < 4) {
        return -1;
      }
      memcpy_s(buffer, 4, input_buf, 4);
      input_buf += 4;
      unread_size -= 4;

      t64 = 0;
      for (j = 0; j < 4; ++j) {
        t64 |= ((u64)buffer[j]) << (16 * j);
      }
      ptr->table[i] = t64;
    }
  }
  // read mac code
  if (unread_size < 8) {
    return -1;
  }
  memcpy_s(ptr->mac, 8, input_buf, 8);

  return 0;
}
