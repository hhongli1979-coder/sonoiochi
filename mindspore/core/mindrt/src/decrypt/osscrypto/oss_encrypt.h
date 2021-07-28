/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: Encrypt
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef OSS_ENCRYPT_H
#define OSS_ENCRYPT_H

#define SHA_256_OUT_LEN (32)
#define AES_KEY_SIZE_128 (128)
#define AES_KEY_SIZE_192 (192)
#define AES_KEY_SIZE_256 (256)
#define AES_GCM_IEVC_LEN (12)
#define AES_GCM_TAG_LEN (16)

typedef struct AESKeySet {
  unsigned char *key;
  int keyLen;
  unsigned char *iv;
} AesKeySet;

int AesCBCDecrypt(unsigned char *out, int *outl, const unsigned char *in, unsigned int inl, const AesKeySet *aesKeySet);

int AesGCMDecrypt(unsigned char *out, int *outl, const unsigned char *in, int inl, const AesKeySet *aesKeySet);

int Pbkdf2HmacSha1(unsigned char *out, unsigned int outLen, const unsigned char *pass, unsigned int passLen,
                   const unsigned char *salt, unsigned int saltLen, int iterationNum);

int Pbkdf2HmacSha256(unsigned char *out, unsigned int outLen, const unsigned char *pass, unsigned int passLen,
                     const unsigned char *salt, unsigned int saltLen, int iterationNum);

int Sha256(unsigned char *out, const unsigned char *data, unsigned int datal);

int OssEncode(char *out, const unsigned char *in, unsigned int inLen);

int OssDecode(unsigned char *out, unsigned int *outLen, const char *in);

#endif
