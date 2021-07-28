/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: material
 * Author: z00356612
 * Create: 2019-1-2
 */

#include "oss_material.h"
#include "oss_encrypt.h"
#include "osscrypto.h"
#include <limits.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <securec.h>

const int HASH_ITERRATION_NUM_MIN = 1000;
const int HASH_ITERRATION_NUM_MAX = 100000;
const int OSS_CIPHER_VERSION = 1;
const int MATERIAL_ENCODE_RADIO = 2;
const int MATERIAL_ENCODE_SHIFT = 1;
const int MATERIAL_ENCODE_BYTE = 8;
static const char ROOT_MATERIAL_INIT[] = {
  -58,  -85,  80,   55,   -26,  -5,   110,  -63,  71,  37,   104,  -9,   -45,  58,   32,   33,   6,    -22,  23,   121,
  79,   -62,  -96,  0,    125,  -45,  -68,  53,   116, 95,   108,  12,   20,   -105, -102, -11,  -62,  -8,   121,  -90,
  80,   55,   35,   -27,  -91,  -51,  29,   74,   -88, -51,  -115, 94,   3,    -85,  -72,  -99,  -65,  93,   44,   86,
  58,   -55,  48,   -52,  -33,  -60,  -77,  -74,  107, -8,   -2,   -6,   115,  -27,  -84,  -11,  -39,  43,   -34,  11,
  3,    3,    -95,  28,   98,   -59,  -96,  -88,  -89, 14,   104,  -104, 99,   63,   12,   61,   68,   -121, 122,  27,
  -68,  -71,  113,  -112, -34,  63,   -51,  119,  109, -81,  1,    20,   -103, -6,   -28,  12,   25,   13,   25,   -97,
  -51,  -72,  -71,  -112, -29,  41,   -12,  -52,  95,  -96,  73,   41,   42,   115,  98,   -82,  -112, -92,  19,   -16,
  -72,  -15,  -69,  62,   -60,  21,   116,  -54,  -11, -110, -2,   73,   -20,  70,   56,   94,   35,   -49,  50,   -88,
  -76,  70,   -121, 52,   -58,  -43,  98,   -45,  113, -94,  -97,  -95,  -96,  9,    -88,  -25,  -26,  97,   123,  -83,
  -48,  -5,   -22,  -79,  87,   40,   18,   -57,  -86, 12,   -107, 101,  118,  53,   -97,  64,   -13,  125,  -27,  58,
  -85,  -49,  -23,  77,   -100, -88,  -28,  65,   -92, 100,  -9,   -49,  -128, -28,  -64,  43,   -35,  33,   -103, -62,
  31,   59,   115,  63,   2,    21,   102,  117,  -66, -71,  -115, -90,  37,   -53,  -125, -48,  -89,  -45,  1,    36,
  102,  91,   -125, -123, 114,  63,   -92,  81,   115, 66,   -42,  -78,  81,   -94,  -91,  -51,  54,   -40,  62,   19,
  -31,  107,  34,   45,   110,  -8,   -75,  104,  58,  97,   65,   83,   -33,  117,  -80,  125,  -103, -87,  -37,  50,
  31,   -32,  -9,   -54,  76,   -108, 38,   116,  41,  18,   115,  -15,  -110, 54,   90,   87,   28,   118,  -90,  -127,
  -59,  4,    -33,  31,   68,   11,   -116, -48,  64,  -25,  -25,  -31,  -32,  17,   -92,  103,  17,   -5,   61,   -125,
  -105, 36,   15,   0,    65,   -3,   97,   -71,  114, -103, -81,  -28,  39,   55,   119,  69,   88,   -59,  -96,  -102,
  -61,  123,  -105, 20,   -40,  -45,  114,  33,   -57, 3,    -57,  115,  -80,  -39,  108,  -79,  114,  45,   -5,   114,
  -50,  81,   105,  15,   51,   99,   -37,  -105, 27,  124,  -20,  -68,  7,    -20,  110,  -119, -63,  51,   -67,  -85,
  109,  24,   79,   -123, -121, -6,   -35,  -69,  62,  76,   21,   48,   -109, -128, -9,   127,  -106, 9,    -42,  -85,
  110,  113,  50,   -46,  29,   -3,   -17,  -84,  82,  -122, -27,  3,    67,   -83,  -30,  50,   100,  -99,  -92,  -68,
  -59,  -72,  39,   0,    -54,  -107, -83,  31,   86,  -123, 9,    -69,  -23,  121,  -65,  70,   -64,  -16,  31,   20,
  123,  -88,  0,    -125, 18,   -87,  64,   96,   -67, 17,   -119, 34,   -19,  -36,  37,   -25,  105,  -69,  -30,  -12,
  -72,  -104, -52,  63,   -69,  29,   -117, -17,  122, -124, -52,  23,   -72,  -106, 119,  -82,  -102, 115,  -71,  -71,
  -105, -111, -42,  -71,  -8,   81,   4,    -64,  -90, 37,   66,   10,   76,   -14,  -8,   -63,  72,   74,   -14,  -3,
  -114, -63,  12,   -106, -18,  5,    -19,  44,   -93, -66,  -33,  -94};

TMaterialDefInfo rootmaterial;

static const off_t MAX_FILE_SIZE = 10485760;  // 100MB

static int CheckMaterialAbstract(const TMaterialDefInfo *info) {
  char out[SHA_256_OUT_LEN] = {0};
  int rtn = 0;
  Sha256((unsigned char *)out, (const unsigned char *)info, sizeof(TMaterialDefInfo) - LEN_ABSTRACT);
  rtn = memcmp(out, info->materialAbstract, SHA_256_OUT_LEN);
  return rtn == 0 ? RTN_OK : RTN_ERR_DECODE;
}

static int GenKey(TOSSKey *key, const TKeyGenAlgInfo *pAlg, const TMaterialInfo *material) {
  if (pAlg->keyIter < HASH_ITERRATION_NUM_MIN || pAlg->keyIter > HASH_ITERRATION_NUM_MAX) {
    return RTN_ERR_PARM;
  }
  int iEcLen = material->materialLen * MATERIAL_ENCODE_RADIO + MATERIAL_ENCODE_SHIFT;
  char *pEc = NULL;
  if (iEcLen <= 0) {
    return RTN_ERR_MALLOC;
  } else {
    pEc = (char *)malloc(iEcLen);
    if (pEc == NULL) {
      return RTN_ERR_MALLOC;
    }
  }

  OssEncode(pEc, (unsigned char *)(material->materialPadd3), material->materialLen);

  int keyLength = pAlg->keyLen;
  if (keyLength != AES_KEY_SIZE_128 && keyLength != AES_KEY_SIZE_192 && keyLength != AES_KEY_SIZE_256) {
    keyLength = AES_KEY_SIZE_128;
  }
  int keyLengthByte = keyLength / MATERIAL_ENCODE_BYTE;
  if (pAlg->keyAlg == PBKDF2_SHA1) {
    Pbkdf2HmacSha1(key->ossKey, keyLengthByte, (unsigned char *)pEc, iEcLen - 1, (unsigned char *)(pAlg->keySalt),
                   LEN_SALT, pAlg->keyIter);
  } else if (pAlg->keyAlg == PBKDF2_SHA256) {
    Pbkdf2HmacSha256(key->ossKey, keyLengthByte, (unsigned char *)pEc, iEcLen - 1, (unsigned char *)(pAlg->keySalt),
                     LEN_SALT, pAlg->keyIter);
  } else {
    free(pEc);
    pEc = NULL;
    return RTN_NOT_SUPPORT_ARG;
  }

  key->ossKeyLen = keyLengthByte;
  free(pEc);
  pEc = NULL;
  return RTN_OK;
}

static void InitMaterial(TMaterialDefInfo *pMaterial) {
  if (IsBigEndian()) {
    return;
  }
  EndianConv(&(pMaterial->materialIndex));
  EndianConv(&(pMaterial->keyGenAlg.keyAlg));
  EndianConv(&(pMaterial->keyGenAlg.keyIter));
  EndianConv(&(pMaterial->keyGenAlg.keyLen));
  EndianConv(&(pMaterial->material.materialLen));
}

static void InitRootMaterial(TMaterialDefInfo *pMaterial) {
  int i = 0;

  InitMaterial(pMaterial);
  for (i = 0; i < LEN_MATERIAL; ++i) {
    pMaterial->material.materialPadd3[i] = pMaterial->material.materialPadd3[i] ^ ROOT_MATERIAL_INIT[i];
  }
}

static int InitWorkMaterialV1(TMaterialDefInfo *pMaterial, TOSSKeySet *rootKeys) {
  int plainmateriallen = 0;
  TOSSEncryptDataV1 *data = (TOSSEncryptDataV1 *)pMaterial->material.materialPadd3;
  TOSSKey *pRootKey = NULL;
  int i = 0;
  if (!pMaterial->material.cIsEncrypt) {
    bool invalidLen =
      (pMaterial->material.materialLen > LEN_MATERIAL + LEN_PADD3) || (pMaterial->material.materialLen <= 0);
    return invalidLen ? RTN_ERR_INIT_FILE : RTN_OK;
  }
  InitMaterial(pMaterial);
  ConvEncryptDataV1(data);
  pRootKey = GetKeyFromKeySet(rootKeys, data->encryptKeyIndex);
  if ((pRootKey == NULL) || (pMaterial->material.materialLen > LEN_MATERIAL + LEN_PADD3) ||
      (pMaterial->material.materialLen <= 0)) {
    return RTN_ERR_INIT_FILE;
  }
  unsigned char *planmaterial = OssMallocFun(pMaterial->material.materialLen);
  if (planmaterial == NULL) {
    return RTN_ERR_MALLOC;
  }
  const size_t materialMaxLen = LEN_MATERIAL + LEN_PADD3;
  AesKeySet aesKeySet;
  aesKeySet.key = pRootKey->ossKey;
  aesKeySet.keyLen = pRootKey->ossKeyLen;
  aesKeySet.iv = (unsigned char *)(data->encryptIv);
  if ((AesCBCDecrypt(planmaterial, &plainmateriallen, (unsigned char *)(data->encryptData),
                     pMaterial->material.materialLen - sizeof(TOSSEncryptDataV1), &aesKeySet)) ||
      (plainmateriallen <= 0) || (plainmateriallen > 0 && (unsigned)(long)plainmateriallen > materialMaxLen)) {
    errno_t rc = memset_s(planmaterial, pMaterial->material.materialLen, 0x00, pMaterial->material.materialLen);
    free(planmaterial);
    // fix codex: needs to check return value
    return (rc == EOK) ? RTN_ERR_INIT_FILE : RTN_ERR_INIT_FILE;
  }
  if (memset_s(pMaterial->material.materialPadd3, materialMaxLen, 0x00, materialMaxLen) != EOK) {
    errno_t rc = memset_s(planmaterial, pMaterial->material.materialLen, 0x00, pMaterial->material.materialLen);
    free(planmaterial);
    // fix codex: needs to check return value
    return (rc == EOK) ? RTN_ERR_MALLOC : RTN_ERR_MALLOC;
  }

  pMaterial->material.materialLen = plainmateriallen;
  pMaterial->material.cIsEncrypt = 0;
  for (i = 0; i < plainmateriallen; i++) {
    pMaterial->material.materialPadd3[i] = planmaterial[i];
  }
  errno_t rc = memset_s(planmaterial, pMaterial->material.materialLen, 0x00, pMaterial->material.materialLen);
  free(planmaterial);
  return (rc == EOK) ? RTN_OK : RTN_ERR_MALLOC;
}

static int MaterialV2Decrypt(const TMaterialDefInfo *pMaterial, unsigned char *planmaterial, int *plainmateriallen,
                             const TOSSEncryptDataV2 *data, TOSSKey *pRootKey) {
  int rtn = 0;
  int tmpInLen = pMaterial->material.materialLen - (int)(sizeof(TOSSEncryptDataV2));
  AesKeySet aesKeySet;
  aesKeySet.key = pRootKey->ossKey;
  aesKeySet.keyLen = pRootKey->ossKeyLen;
  aesKeySet.iv = (unsigned char *)(data->aIV);
  if (data->iAlgoType == AES256_GCM) {
    rtn = AesGCMDecrypt(planmaterial, plainmateriallen, (const unsigned char *)data->aData, tmpInLen, &aesKeySet);
  } else {
    rtn = AesCBCDecrypt(planmaterial, plainmateriallen, (const unsigned char *)data->aData, tmpInLen, &aesKeySet);
  }

  return rtn;
}

static int WriteMaterial(TMaterialDefInfo *pMaterial, unsigned char *planmaterial, int plainmateriallen) {
  size_t tmpMaterialLen = (unsigned int)pMaterial->material.materialLen;
  if (memset_s(pMaterial->material.materialPadd3, LEN_MATERIAL + LEN_PADD3, 0x00, tmpMaterialLen) != EOK) {
    free(planmaterial);
    planmaterial = NULL;
    return RTN_ERR_MALLOC;
  }
  pMaterial->material.materialLen = plainmateriallen;
  pMaterial->material.cIsEncrypt = 0;

  int i = 0;
  for (; i < plainmateriallen; i++) {
    pMaterial->material.materialPadd3[i] = (char)planmaterial[i];
  }
  free(planmaterial);
  planmaterial = NULL;
  return RTN_OK;
}

static int InitWorkMaterialV2(TMaterialDefInfo *pMaterial, TOSSKeySet *rootKeys) {
  if (pMaterial == NULL || rootKeys == NULL) {
    return RTN_ERR_PARM;
  }

  int plainmateriallen = 0;
  TOSSEncryptDataV2 *data = (TOSSEncryptDataV2 *)pMaterial->material.materialPadd3;
  TOSSKey workKeyNew;
  TKeyGenAlgInfo keyGenAlg;

  if (!pMaterial->material.cIsEncrypt) {
    return RTN_OK;
  }

  InitMaterial(pMaterial);
  ConvEncryptDataV2(data);

  TOSSKey *pRootKey = GetKeyFromKeySet(rootKeys, data->iKeylindex);
  if (pRootKey == NULL) {
    return RTN_ERR_INIT_NO_ROOT_KEY;
  }
  keyGenAlg.keyAlg = rootmaterial.keyGenAlg.keyAlg;
  keyGenAlg.keyIter = rootmaterial.keyGenAlg.keyIter;
  keyGenAlg.keyLen = GetKenLenFromCBC(data->iAlgoType);
  if (memcpy_s(keyGenAlg.keySalt, LEN_SALT, data->aSalt, LEN_SALT) != EOK) {
    return RTN_ERR_MALLOC;
  }
  int rtn = GenKey(&workKeyNew, &keyGenAlg, &rootmaterial.material);
  if (rtn != RTN_OK) {
    return rtn;
  }
  pRootKey = &workKeyNew;
  if (pMaterial->material.materialLen > LEN_MATERIAL + LEN_PADD3) {
    return RTN_ERR_INIT_FILE;
  }

  unsigned char *planmaterial = (unsigned char *)malloc((unsigned int)pMaterial->material.materialLen);
  if (planmaterial == NULL) {
    return RTN_ERR_MALLOC;
  }
  if (MaterialV2Decrypt(pMaterial, planmaterial, &plainmateriallen, data, pRootKey) != 0) {
    free(planmaterial);
    return RTN_ERR_INIT_FILE;
  }

  return WriteMaterial(pMaterial, planmaterial, plainmateriallen);
}

static int InitWorkMaterial(TMaterialDefInfo *pMaterial, TOSSKeySet *rootKeys) {
  int rtn;
  int version = 0;
  if (memcpy_s(&version, sizeof(version), pMaterial->material.materialPadd3, sizeof(version)) != EOK) {
    return RTN_ERR_MALLOC;
  }

  if (!IsBigEndian()) {
    EndianConv(&version);
  }

  if (version == OSS_CIPHER_VERSION1) {
    rtn = InitWorkMaterialV1(pMaterial, rootKeys);
  } else if (version == OSS_CIPHER_VERSION2) {
    rtn = InitWorkMaterialV2(pMaterial, rootKeys);
  } else {
    rtn = RTN_ERR_VERSION;
  }

  return rtn;
}

static void WriteKey(TOSSKeySet *keys, int keynum, int maxIndexPos) {
  keys->ossKeyVersion = OSS_CIPHER_VERSION2;
  keys->ossKeyNum = keynum;
  keys->ossKeyLatestPos = maxIndexPos;
}

int GenKeysFromFile(TOSSKeySet *keys, TMaterialDefInfo *material, FILE *fp, TOSSKeySet *rootKey,
                    const char *workKeyPath) {
  int keynum = 0;
  int maxIndex = 0;
  int maxIndexPos = 0;
  int rtnCode = 0;
  for (;;) {
    if (fread((void *)material, sizeof(TMaterialDefInfo), 1, fp) != 1 || keynum >= MAX_MATERIAL_NUM) {
      // The reading fails or the number of keys reaches the maximum.
      break;
    }
    if (CheckMaterialAbstract(material) != RTN_OK) {
      continue;
    }
    if (workKeyPath == NULL) {
      InitRootMaterial(material);
      if (memcpy_s(&rootmaterial, sizeof(rootmaterial), material, sizeof(rootmaterial)) != EOK) {
        continue;
      }
    } else {
      if (InitWorkMaterial(material, rootKey) != RTN_OK) {
        continue;
      }
      if (keys->materialDef != NULL) {
        if (memcpy_s(((TMaterialDefInfo *)keys->materialDef) + material->materialIndex, sizeof(TMaterialDefInfo),
                     material, sizeof(TMaterialDefInfo)) != EOK) {
          continue;
        }
      }
    }
    int rtn = GenKey(keys->ossKeys + keynum, &(material->keyGenAlg), &(material->material));
    if (rtn != RTN_OK) {
      rtnCode = rtn;
      break;
    }
    keys->ossKeys[keynum].ossKeyIndex = material->materialIndex;
    keys->ossKeys[keynum].ossKeyLen = material->keyGenAlg.keyLen;
    ++keynum;
    if (material->materialIndex >= maxIndex) {
      maxIndex = material->materialIndex;
      maxIndexPos = keynum - 1;
    }
  }
  fclose(fp);
  if (keynum == 0) {
    return RTN_ERR_INIT_FILE;
  }
  WriteKey(keys, keynum, maxIndexPos);
  return rtnCode;
}

int GenKeys(TOSSKeySet *keys, const char *rootKeyPath, const char *workKeyPath) {
  FILE *fp = NULL;
  TMaterialDefInfo material;
  const char *materialfile = NULL;
  TOSSKeySet rootKey = {0};

  materialfile = workKeyPath == NULL ? rootKeyPath : workKeyPath;

  if (materialfile == NULL) {
    return RTN_ERR_INIT_NO_FILE;
  }

  if (workKeyPath != NULL) {
    // For non-root materials, parse and decrypt the materials, decrypt the materials, and then generate keys.
    int rtn = GenKeys(&rootKey, rootKeyPath, NULL);
    if (rtn != RTN_OK) {
      return rtn;
    }
  }

  char pathCheck[PATH_MAX] = {0};

  if (realpath(materialfile, pathCheck) == NULL) {
    return RTN_ERR_INIT_NO_FILE;
  }

  struct stat buf = {0};
  int rtn = stat(pathCheck, &buf);
  if (rtn != 0) {
    return RTN_ERR_INIT_NO_FILE;
  }

  if (buf.st_size > MAX_FILE_SIZE) {
    return RTN_ERR_FILE_CHECK;
  }

  if ((fp = fopen(pathCheck, "rb")) == 0) {
    return RTN_ERR_INIT_NO_FILE;
  }
  materialfile = NULL;

  return GenKeysFromFile(keys, &material, fp, &rootKey, workKeyPath);
}

int ReloadKeys(TOSSKeySet *keys, const char *rootKeyPath, const char *workKeyPath) {
  return GenKeys(keys, rootKeyPath, workKeyPath);
}

int GenKeyNew(TOSSKey *key, const TKeyGenAlgInfo *pAlg, const TMaterialInfo *material) {
  return GenKey(key, pAlg, material);
}
