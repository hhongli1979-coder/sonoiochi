/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: crypto
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef OSS_CIPHER_H
#define OSS_CIPHER_H

#include "openssl/aes.h"
#include <sys/stat.h>
#include "oss_encrypt.h"

#define BUFFER_LEN (1024)

// Irreversible password encryption, IV length
#define PXX_IV_LEN (16)
// Password irreversible encryption, result length
#define PXX_HASH_LEN (32)
// Irreversible encryption and iteration times
#define PXX_ITE (50000)
// Irreversible encryption, pbkdf2sha1
#define PXX_ALG_PBKDF2SHA1 (1)
// Irreversible encryption, pbkdf2sha256
#define PXX_ALG_PBKDF2SHA256 (2)
/*Checksum len*/
#define LEN_CHECKSUM (32)
/*Salt length*/
#define LEN_SALT (32)
// A material file can contain a maximum of 1024 keys.
#define MAX_KEY_NUM (1024)
// The key contains a maximum of 32 bytes, corresponding to 256bit.
#define MAX_KEY_LENGTH (32)

extern const int OSS_CIPHER_VERSION1;
extern const int OSS_CIPHER_VERSION2;

enum EM_AES_ALGO_TYPE {
  AES128_CBC = 1, /*aes algorithm type 128*/
  AES192_CBC = 2, /*aes algorithm type 192*/
  AES256_CBC = 3, /*aes algorithm type 256*/
  AES256_GCM = 4, /*aes algorithm type 256*/
};

typedef struct TOSSKey {
  int ossKeyIndex;
  int ossKeyLen;
  unsigned char ossKey[MAX_KEY_LENGTH];
} TOSSKey;

typedef struct TOSSKeySet {
  int ossKeyVersion;
  int ossKeyNum;
  // Latest key position and oss3.0 key replacement requirement. The latest key is used for each encryption.
  int ossKeyLatestPos;
  TOSSKey ossKeys[MAX_KEY_NUM];
  void *materialDef;
} TOSSKeySet;

typedef struct TCipherContext {
  // = 1: The data is initialized from the stream data. = 0: The file is initialized from the file.
  int fromStream;
  char *rootKeyPath;    // Full path of the root key.
  time_t rootKeyMtime;  // Root key change time
  char *workKeyPath;    // Full path of work materials
  time_t workKeyMtime;  // Work Material Modification Time
  TOSSKeySet workKey;
} TCipherContext;

// Encrypted data content.
typedef struct TOSSEncryptDataV1 {
  int encryptVersion;
  int encryptKeyIndex;
  char encryptIv[AES_BLOCK_SIZE];
  char encryptData[];
} TOSSEncryptDataV1;

typedef struct TOSSEncryptDataV2 {
  int iVersion;
  int iKeylindex;
  char aMaterialHash[LEN_CHECKSUM];
  int iKdfType;
  int iIteration;
  char aSalt[LEN_SALT];
  int iAlgoType;
  char aIV[AES_BLOCK_SIZE];
  char aData[];
} TOSSEncryptDataV2;

typedef struct TOSSPxxData {
  int ossDataVersion;
  char ossDataIv[PXX_IV_LEN];
  char ossData[PXX_HASH_LEN];
} TOSSPxxData;

int IsBigEndian();

/*
 * If the byte sequence of the running platform is the small end system, perform a big-endian exchange.
 * Because the key can be replaced, the int is the big-endian storage.
 */
void EndianConv(int *i);

// Convert the multi-byte part in the ciphertext based on the platform size and size.
void ConvEncryptDataV1(TOSSEncryptDataV1 *data);
void ConvEncryptDataV2(TOSSEncryptDataV2 *data);

TOSSKey *GetKeyFromKeySet(TOSSKeySet *keyset, int index);

int GetKenLenFromCBC(int iType);

unsigned char *OssMallocFun(size_t mallocSize);
#endif
