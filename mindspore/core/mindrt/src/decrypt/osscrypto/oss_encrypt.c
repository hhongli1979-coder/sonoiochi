/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: Encrypt
 * Author: z00356612
 * Create: 2019-1-2
 */

#include "oss_encrypt.h"
#include <string.h>
#include <securec.h>
#include "openssl/evp.h"
#include "openssl/hmac.h"
#include "openssl/rand.h"
#include "openssl/sha.h"

const char X_CHAR_0 = '0';
const char X_CHAR_1 = '1';
const char X_CHAR_2 = '2';
const char X_CHAR_3 = '3';
const char X_CHAR_4 = '4';
const char X_CHAR_5 = '5';
const char X_CHAR_6 = '6';
const char X_CHAR_7 = '7';
const char X_CHAR_8 = '8';
const char X_CHAR_9 = '9';
const char X_CHAR_A = 'A';
const char X_CHAR_B = 'B';
const char X_CHAR_C = 'C';
const char X_CHAR_D = 'D';
const char X_CHAR_E = 'E';
const char X_CHAR_F = 'F';

const unsigned int STR_TO_BIN_SHIFT = 4;
const unsigned int OSS_ENCODE_COEFFICIENT = 2;
const unsigned int OSS_ENCODE_CONSTANTS = 1;

int AesGCMDecrypt(unsigned char *out, int *outl, const unsigned char *in, int inl, const AesKeySet *aesKeySet) {
  if (outl == NULL || out == NULL || in == NULL || aesKeySet == NULL) {
    return 1;
  }
  EVP_CIPHER_CTX *ctx;
  ctx = EVP_CIPHER_CTX_new();
  if (ctx == NULL) {
    return 1;
  }
  int blockLen = 0;
  *outl = 0;

  const EVP_CIPHER *cipher = EVP_aes_256_gcm();

  if (!EVP_DecryptInit_ex(ctx, cipher, NULL, NULL, NULL)) {
    EVP_CIPHER_CTX_free(ctx);
    return 1;
  }

#if OPENSSL_VERSION_NUMBER >= 0x10100000L
  EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_AEAD_SET_IVLEN, AES_GCM_IEVC_LEN, NULL);
#endif
  if (!EVP_DecryptInit_ex(ctx, NULL, NULL, aesKeySet->key, aesKeySet->iv)) {
    EVP_CIPHER_CTX_free(ctx);
    return 1;
  }

  if (!EVP_DecryptUpdate(ctx, out, &blockLen, in, inl)) {
    EVP_CIPHER_CTX_free(ctx);
    return 1;
  }
  *outl = blockLen;

#if OPENSSL_VERSION_NUMBER >= 0x10100000L
  EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, AES_GCM_TAG_LEN, (void *)(in + inl - AES_GCM_TAG_LEN));
#endif

  EVP_DecryptFinal_ex(ctx, out + blockLen, &blockLen);

  EVP_CIPHER_CTX_free(ctx);
  *outl -= AES_GCM_TAG_LEN;
  return 0;
}

int AesCBCDecrypt(unsigned char *out, int *outl, const unsigned char *in, unsigned int inl,
                  const AesKeySet *aesKeySet) {
  EVP_CIPHER_CTX *ctx = NULL;
  int blockLen = 0;
  *outl = 0;

  ctx = EVP_CIPHER_CTX_new();
  EVP_CIPHER_CTX_set_padding(ctx, 1);

  const EVP_CIPHER *cipher = NULL;
  if (aesKeySet->keyLen == AES_KEY_SIZE_128) {
    cipher = EVP_aes_128_cbc();
  } else if (aesKeySet->keyLen == AES_KEY_SIZE_192) {
    cipher = EVP_aes_192_cbc();
  } else {
    cipher = EVP_aes_256_cbc();
  }

  if (!EVP_DecryptInit_ex(ctx, cipher, NULL, aesKeySet->key, aesKeySet->iv)) {
    EVP_CIPHER_CTX_free(ctx);
    return 1;
  }

  if (!EVP_DecryptUpdate(ctx, out, &blockLen, in, inl)) {
    EVP_CIPHER_CTX_free(ctx);
    return 1;
  }
  *outl += blockLen;

  if (!EVP_DecryptFinal_ex(ctx, out + blockLen, &blockLen)) {
    EVP_CIPHER_CTX_free(ctx);
    return 1;
  }

  EVP_CIPHER_CTX_free(ctx);
  *outl += blockLen;

  return 0;
}

int Pbkdf2HmacSha1(unsigned char *out, unsigned int outLen, const unsigned char *pass, unsigned int passLen,
                   const unsigned char *salt, unsigned int saltLen, int iterationNum) {
  return PKCS5_PBKDF2_HMAC_SHA1((const char *)pass, passLen, salt, saltLen, iterationNum, outLen, out);
}

int Pbkdf2HmacSha256(unsigned char *out, unsigned int outLen, const unsigned char *pass, unsigned int passLen,
                     const unsigned char *salt, unsigned int saltLen, int iterationNum) {
  return PKCS5_PBKDF2_HMAC((const char *)pass, passLen, salt, saltLen, iterationNum, EVP_sha256(), outLen, out);
}

int Sha256(unsigned char *out, const unsigned char *data, unsigned int datal) {
  SHA256_CTX ctx;

  SHA256_Init(&ctx);
  SHA256_Update(&ctx, data, datal);
  SHA256_Final(out, &ctx);
  return 0;
}

char Asc2bin(char hwChar) {
  if (hwChar >= '0' && hwChar <= '9') {
    return hwChar - '0';
  }
  if (hwChar >= 'A' && hwChar <= 'F') {
    return (hwChar - 'A') + 10;
  }
  if (hwChar >= 'a' && hwChar <= 'f') {
    return (hwChar - 'a') + 10;
  }
  return 0;
}

unsigned char Str2bin(const char *in) {
  unsigned char h = (unsigned char)(Asc2bin(in[0]));
  unsigned char l = (unsigned char)(Asc2bin(in[1]));
  return ((h << STR_TO_BIN_SHIFT) + l);
}

void Bin2str(char *out, const unsigned char in) {
  char conv[] = {X_CHAR_0, X_CHAR_1, X_CHAR_2, X_CHAR_3, X_CHAR_4, X_CHAR_5, X_CHAR_6, X_CHAR_7,
                 X_CHAR_8, X_CHAR_9, X_CHAR_A, X_CHAR_B, X_CHAR_C, X_CHAR_D, X_CHAR_E, X_CHAR_F};
  out[0] = conv[in >> STR_TO_BIN_SHIFT];
  out[1] = conv[in & 0x0F];
}

int OssEncode(char *out, const unsigned char *in, unsigned int inLen) {
  unsigned int outLen = inLen * OSS_ENCODE_COEFFICIENT + OSS_ENCODE_CONSTANTS;
  unsigned int i = 0;
  out[outLen - 1] = '\0';
  for (i = 0; i < inLen; ++i) {
    Bin2str(out + (long)(OSS_ENCODE_COEFFICIENT * i), in[i]);
  }
  return 0;
}

int OssDecode(unsigned char *out, unsigned int *outLen, const char *in) {
  if (out == NULL || outLen == NULL || in == NULL) {
    return 1;
  }
  unsigned int strLen = strlen(in);
  unsigned int i = 0;
  unsigned int dataLen = strLen / OSS_ENCODE_COEFFICIENT;
  *outLen = 0;
  if (strLen % OSS_ENCODE_COEFFICIENT != 0) {
    return 1;
  }
  for (i = 0; i < dataLen; ++i) {
    out[i] = Str2bin(in + (long)(OSS_ENCODE_COEFFICIENT * i));
  }
  *outLen = dataLen;
  return 0;
}
