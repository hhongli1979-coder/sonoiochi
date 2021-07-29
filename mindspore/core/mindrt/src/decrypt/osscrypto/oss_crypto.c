/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: crypto
 * Author: z00356612
 * Create: 2019-1-2
 */

#include "oss_crypto.h"
#include "oss_material.h"
#include "osscrypto.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <securec.h>

// length of platform cleartext/ciphertext
const int INTERNAL_PLAIN_TEXT_MAX_LEN = 256;
const int INTERNAL_CIPHER_TEXT_MAX_LEN = 1024;
const int INTERNAL_OUTPUT_PASSWD_LEN = 512;
// encrypt length  multiple
const unsigned int ENCRYPT_LENGTH_MULTIPLE = 4;
const unsigned int ENCRYPT_LENGTH_LASTINDEX = 3;
const unsigned int DECRYPT_COEFFICIENT = 2;
const int OSS_CIPHER_VERSION1 = 1;
const int OSS_CIPHER_VERSION2 = 2;

unsigned char *OssMallocFun(size_t mallocSize) {
  if (mallocSize == 0) {
    return NULL;
  }

  unsigned char *tmp = (unsigned char *)malloc(mallocSize);
  if (tmp == NULL) {
    return NULL;
  }

  errno_t rc = memset_s(tmp, mallocSize, 0, mallocSize);
  if (rc != EOK) {
    free(tmp);
    return NULL;
  }
  return tmp;
}

int IsBigEndian() {
  struct {
    union {
      char arr[ENCRYPT_LENGTH_MULTIPLE];
      int i;
    };
  } tmp;
  tmp.i = 1;
  return tmp.arr[ENCRYPT_LENGTH_LASTINDEX];
}

void EndianConv(int *cha) {
  char *pChar = (char *)cha;
  char tmpChar = 0;
  tmpChar = pChar[0];
  pChar[0] = pChar[3];
  pChar[3] = tmpChar;
  tmpChar = pChar[1];
  pChar[1] = pChar[2];
  pChar[2] = tmpChar;
}

void ConvEncryptDataV1(TOSSEncryptDataV1 *data) {
  if (IsBigEndian()) {
    return;
  }
  EndianConv(&(data->encryptVersion));
  EndianConv(&(data->encryptKeyIndex));
}

void ConvEncryptDataV2(TOSSEncryptDataV2 *data) {
  if (data == NULL) {
    return;
  }
  if (IsBigEndian()) {
    return;
  }
  EndianConv(&(data->iVersion));
  EndianConv(&(data->iKeylindex));
  EndianConv(&(data->iAlgoType));
  EndianConv(&(data->iIteration));
  EndianConv(&(data->iKdfType));
}

// set the modification time of keyfile
int SetKeyFileMTime(TCipherContext *ctx, const char *rootKeyPath, const char *workKeyPath) {
  struct stat buf = {0};

  int rtn = stat(rootKeyPath, &buf);
  if (rtn != 0) {
    return 1;
  }
  ctx->rootKeyMtime = buf.st_mtime;
  rtn = stat(workKeyPath, &buf);
  if (rtn != 0) {
    return 1;
  }
  ctx->workKeyMtime = buf.st_mtime;
  return 0;
}

void UpdataKeyFileMTime(TCipherContext *ctx) { SetKeyFileMTime(ctx, ctx->rootKeyPath, ctx->workKeyPath); }

TOSSKey *GetKeyFromKeySet(TOSSKeySet *keyset, int index) {
  TOSSKey *key = NULL;
  TOSSKey *tmp = NULL;
  int keyIndex = 0;
  for (keyIndex = 0; keyIndex < keyset->ossKeyNum; ++keyIndex) {
    tmp = keyset->ossKeys + keyIndex;
    if (tmp->ossKeyIndex == index) {
      key = tmp;
      break;
    }
  }
  return key;
}

TOSSKey *GetKeyWithReload(TCipherContext *ctx, int index) {
  TOSSKey *key = NULL;
  TOSSKeySet tmpkeys;

  key = GetKeyFromKeySet(&(ctx->workKey), index);
  if (key != NULL) {
    return key;
  }
  int rtn = ReloadKeys(&tmpkeys, ctx->rootKeyPath, ctx->workKeyPath);
  if (rtn != RTN_OK) {
    return NULL;
  }

  errno_t rc = EOK;
  rc = memcpy_s((char *)&(ctx->workKey), sizeof(TOSSKeySet), (char *)&tmpkeys, sizeof(TOSSKeySet));
  if (rc != EOK) {
    return NULL;
  }

  key = GetKeyFromKeySet(&(ctx->workKey), index);
  UpdataKeyFileMTime(ctx);
  return key;
}

int FileChanged(const TCipherContext *ctx) {
  struct stat buf = {0};

  int rtn = stat(ctx->rootKeyPath, &buf);
  if (rtn != 0) {
    // If the file does not exist, the file does not change. Otherwise, the update fails.
    return 0;
  }
  time_t tmpRootMtime = buf.st_mtime;
  rtn = stat(ctx->workKeyPath, &buf);
  if (rtn != 0) {
    return 0;
  }
  time_t tmpWorkMtime = buf.st_mtime;
  if (tmpWorkMtime == ctx->workKeyMtime && tmpRootMtime == ctx->rootKeyMtime) {
    return 0;
  }
  return 1;
}

void CleanTCipherContext(TCipherContext *context) {
  if (context->rootKeyPath != NULL) {
    free(context->rootKeyPath);
  }
  if (context->workKeyPath != NULL) {
    free(context->workKeyPath);
  }
  if (context->workKey.materialDef != NULL) {
    free(context->workKey.materialDef);
  }
  free((char *)context);
}

TCipherContext *CreateTCipherContext(const char *rootKeyPath, const char *workKeyPath) {
  TCipherContext *context = NULL;
  context = (TCipherContext *)malloc(sizeof(TCipherContext));
  if (context == NULL) {
    return NULL;
  }

  context->rootKeyPath = NULL;
  context->workKeyPath = NULL;
  context->fromStream = 0;

  context->rootKeyPath = malloc(strlen(rootKeyPath) + 1);

  errno_t rc = EOK;
  if (context->rootKeyPath != NULL) {
    rc = memcpy_s(context->rootKeyPath, strlen(rootKeyPath) + 1, rootKeyPath, strlen(rootKeyPath) + 1);
    if (rc != EOK) {
      CleanTCipherContext(context);
      return NULL;
    }
  }

  if (workKeyPath != NULL) {
    context->workKeyPath = malloc(strlen(workKeyPath) + 1);
    if (context->workKeyPath != NULL) {
      rc = memcpy_s(context->workKeyPath, strlen(workKeyPath) + 1, workKeyPath, strlen(workKeyPath) + 1);
      if (rc != EOK) {
        CleanTCipherContext(context);
        return NULL;
      }
      context->workKey.materialDef = (TMaterialDefInfo *)malloc(sizeof(TMaterialDefInfo) * (MAX_KEY_NUM + 1));
    }
  }
  context->workKey.ossKeyVersion = 0;
  context->workKey.ossKeyLatestPos = -1;
  context->workKey.ossKeyNum = 0;
  return context;
}

int OssCipherInitFromFile(OSSCipherContext *ctx, const char *rootKeyPath, const char *workKeyPath) {
  if (ctx == NULL || rootKeyPath == NULL || workKeyPath == NULL) {
    return RTN_ERR_PARM;
  }
  TCipherContext *context = NULL;
  context = CreateTCipherContext(rootKeyPath, workKeyPath);
  if (context == NULL) {
    return RTN_ERR_MALLOC;
  }

  int rtn = SetKeyFileMTime(context, rootKeyPath, workKeyPath);
  if (rtn != 0) {
    CleanTCipherContext(context);
    return RTN_ERR_INIT_NO_FILE;
  }

  rtn = GenKeys(&(context->workKey), rootKeyPath, workKeyPath);
  if (rtn != RTN_OK) {
    CleanTCipherContext(context);
    return rtn;
  }
  *ctx = (OSSCipherContext)context;
  return RTN_OK;
}

void OssCipherContextCleanup(OSSCipherContext ctx) {
  TCipherContext *context = (TCipherContext *)ctx;
  CleanTCipherContext(context);
}

int GetKenLenFromCBC(int iType) {
  int keyLen;

  switch (iType) {
    case AES128_CBC:
      keyLen = AES_KEY_SIZE_128;
      break;
    case AES192_CBC:
      keyLen = AES_KEY_SIZE_192;
      break;
    case AES256_GCM:
    case AES256_CBC:
      keyLen = AES_KEY_SIZE_256;
      break;
    default:
      keyLen = AES_KEY_SIZE_256;
  }

  return keyLen;
}

int OssDecryptBinV1(OSSCipherContext ctx, unsigned char *out, unsigned int *outLen, const unsigned char *in,
                    unsigned int inLen) {
  if (ctx == NULL || out == NULL || outLen == NULL || in == NULL) {
    return RTN_ERR_PARM;
  }
  TCipherContext *context = (TCipherContext *)ctx;
  const TOSSEncryptDataV1 *data = (const TOSSEncryptDataV1 *)(const void *)in;
  unsigned char tmp[OSS_CIPHER_MAX] = {0};
  int tmpl = 0;
  TOSSKey *key = NULL;

  int index = data->encryptKeyIndex;
  if (!IsBigEndian()) {
    EndianConv(&index);
  }
  key = GetKeyWithReload(context, index);
  if (key == NULL) {
    return RTN_ERR_NO_KEY;
  }

  errno_t rc = EOK;
  AesKeySet aesKeySet;
  aesKeySet.key = key->ossKey;
  aesKeySet.keyLen = key->ossKeyLen;
  aesKeySet.iv = (unsigned char *)(data->encryptIv);
  int rtn =
    AesCBCDecrypt(tmp, &tmpl, (unsigned char *)(data->encryptData), inLen - sizeof(TOSSEncryptDataV1), &aesKeySet);
  if (rtn != 0) {
    rc = memset_s(tmp, sizeof(tmp), 0x00, sizeof(tmp));
    return (rc == EOK) ? RTN_ERR_DECODE : RTN_ERR_MALLOC;
  }
  rc = memcpy_s(out, INTERNAL_OUTPUT_PASSWD_LEN, tmp, tmpl);
  if (rc != EOK) {
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    // fix codex: needs to check the return value
    return (memset_s(tmp, sizeof(tmp), 0x00, sizeof(tmp)) == EOK) ? RTN_ERR_MALLOC : RTN_ERR_MALLOC;
  }
  *outLen = tmpl;
  return (memset_s(tmp, sizeof(tmp), 0x00, sizeof(tmp)) == EOK) ? RTN_OK : RTN_ERR_MALLOC;
}

static void InitAesKeySet(AesKeySet *aesKeySet, TOSSKey *workKeyNew, TOSSEncryptDataV2 *data) {
  aesKeySet->key = workKeyNew->ossKey;
  aesKeySet->keyLen = workKeyNew->ossKeyLen;
  aesKeySet->iv = (unsigned char *)(data->aIV);
}

int OssDecryptBinV2(OSSCipherContext ctx, unsigned char *out, int *outLen, const unsigned char *in, int inLen) {
  TCipherContext *context = (TCipherContext *)ctx;
  TOSSEncryptDataV2 *data = (TOSSEncryptDataV2 *)in;
  unsigned char tmp[OSS_CIPHER_TEXT_MAX_LEN] = {0};
  int tmpl = 0;
  TOSSKey workKeyNew;
  TKeyGenAlgInfo keyGenAlg;

  int index = data->iKeylindex;
  if (!IsBigEndian()) {
    EndianConv(&index);
  }
  TOSSKey *key = GetKeyWithReload(context, index);
  if (key == NULL) {
    return RTN_ERR_NO_KEY;
  }

  int iAlgoType = data->iAlgoType;
  if (!IsBigEndian()) {
    EndianConv(&iAlgoType);
  }

  TMaterialDefInfo *materialDef = context->workKey.materialDef;
  materialDef = &materialDef[key->ossKeyIndex];
  keyGenAlg.keyAlg = materialDef->keyGenAlg.keyAlg;
  keyGenAlg.keyIter = materialDef->keyGenAlg.keyIter;
  keyGenAlg.keyLen = GetKenLenFromCBC(iAlgoType);
  if (memcpy_s(keyGenAlg.keySalt, LEN_SALT, data->aSalt, LEN_SALT) != EOK) {
    return RTN_ERR_MALLOC;
  }
  int rtn = GenKeyNew(&workKeyNew, &keyGenAlg, &(materialDef->material));
  if (rtn != RTN_OK) {
    return rtn;
  }

  AesKeySet aesKeySet;
  InitAesKeySet(&aesKeySet, &workKeyNew, data);
  if (iAlgoType == AES256_GCM) {
    rtn = AesGCMDecrypt(tmp, &tmpl, (const unsigned char *)data->aData, inLen - sizeof(TOSSEncryptDataV2), &aesKeySet);
  } else {
    rtn = AesCBCDecrypt(tmp, &tmpl, (const unsigned char *)data->aData, inLen - sizeof(TOSSEncryptDataV2), &aesKeySet);
  }
  if (rtn != 0) {
    // for cdoex: needs to check return value
    return (memset_s(tmp, sizeof(tmp), 0x00, sizeof(tmp)) == EOK) ? RTN_ERR_DECODE : RTN_ERR_DECODE;
  }

  if (memcpy_s(out, tmpl, tmp, tmpl) != EOK) {
    // for cdoex: needs to check return value
    return (memset_s(tmp, sizeof(tmp), 0x00, sizeof(tmp)) == EOK) ? RTN_ERR_MALLOC : RTN_ERR_MALLOC;
  }
  *outLen = tmpl;
  return (memset_s(tmp, sizeof(tmp), 0x00, sizeof(tmp)) == EOK) ? RTN_OK : RTN_ERR_MALLOC;
}

int OssDecrypt(OSSCipherContext ctx, char *out, unsigned int *outl, const char *in) {
  if (out == NULL || ctx == NULL || in == NULL || strlen(in) > OSS_CIPHER_MAX) {
    return RTN_ERR_PARM;
  }

  unsigned char tmp[BUFFER_LEN] = {0};
  unsigned int tmpl = 0;

  out[0] = '\0';

  int rtn = OssDecode(tmp, &tmpl, in);
  if (rtn != 0) {
    return RTN_ERR_PARM;
  }
  int version = 0;
  if (memcpy_s(&version, sizeof(version), tmp, sizeof(version)) != EOK) {
    return RTN_ERR_MALLOC;
  }
  if (!IsBigEndian()) {
    EndianConv(&version);
  }
  if (version == OSS_CIPHER_VERSION1) {
    rtn = OssDecryptBinV1(ctx, (unsigned char *)out, outl, tmp, tmpl);
  } else if (version == OSS_CIPHER_VERSION2) {
    rtn = OssDecryptBinV2(ctx, (unsigned char *)out, (int *)outl, tmp, tmpl);
  } else {
    rtn = RTN_ERR_VERSION;
  }

  if (rtn != RTN_OK) {
    return rtn;
  }
  out[*outl] = '\0';
  return RTN_OK;
}
