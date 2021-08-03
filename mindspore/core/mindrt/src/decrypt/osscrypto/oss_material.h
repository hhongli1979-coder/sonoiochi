/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: material
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef OSS_MATERIAL_H
#define OSS_MATERIAL_H

#include "oss_crypto.h"

#define LEN_MATERIAL (512)
#define LEN_ABSTRACT (32)

#define LEN_PADD1 (3)
#define LEN_PADD2 (71)
#define LEN_PADD3 (352)

#define MAX_MATERIAL_NUM (1024)

#pragma pack(1)
enum EM_KEY_GENERATE_ALG {
  PBKDF2_SHA1 = 1,    // Key generation algorithm
  PBKDF2_SHA256 = 2,  // Key generation algorithm
};

typedef struct KeyGenAlgInfo {
  int keyAlg;   // Key Generation Algorithm No.
  int keyIter;  // Iteration times
  int keyLen;
  char keySalt[LEN_SALT];
} TKeyGenAlgInfo;

typedef struct MaterialInfo {
  int materialLen;
  char cIsEncrypt;
  char materialPadd2[LEN_PADD2];
  char materialPadd3[LEN_MATERIAL + LEN_PADD3];
} TMaterialInfo;

typedef struct MaterialDefInfo {
  char materialFileVersion;
  char materialPadd1[LEN_PADD1];
  int materialIndex;
  TKeyGenAlgInfo keyGenAlg;
  TMaterialInfo material;
  char materialAbstract[LEN_ABSTRACT];
} TMaterialDefInfo;
#pragma pack()

int GenKeys(TOSSKeySet *keys, const char *rootKeyPath, const char *workKeyPath);

int ReloadKeys(TOSSKeySet *keys, const char *rootKeyPath, const char *workKeyPath);

int GenKeyNew(TOSSKey *key, const TKeyGenAlgInfo *pAlg, const TMaterialInfo *material);
#endif
