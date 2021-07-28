/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: osscrypto
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef OSS_OSSCIPHER_H
#define OSS_OSSCIPHER_H

#ifdef __cplusplus
extern "C" {
#endif
enum RTN_CODE {
  RTN_OK = 0,
  RTN_ERR_PARM = 10,              // Parameter error.
  RTN_ERR_INIT_FILE = 21,         // The material file is incorrect.
  RTN_ERR_INIT_NO_FILE = 22,      // Failed to open the file.
  RTN_ERR_INIT_NO_ROOT_KEY = 23,  // No corresponding root key.
  RTN_NOT_SUPPORT_ARG = 24,       // The key generation algorithm is not supported.
  RTN_ERR_FILE_CHECK = 25,        // File is too big in checking.

  RTN_ERR_NOINIT = 30,
  RTN_ERR_VERSION = 31,
  RTN_ERR_NO_KEY = 32,
  RTN_ERR_DECODE = 40,

  RTN_ERR_MALLOC = 51,  // malloc error
};

#define OSS_CIPHER_MAX (8192)
#define OSS_CIPHER_TEXT_MAX_LEN (32768UL)

typedef unsigned char *OSSCipherContext;
/*
 * Initializing Encryption and Decryption
 * A material file is used to construct encryption and decryption context information. The material file needs to be
 * read and parsed. You are advised to save context information. Do not invoke this interface each time encryption and
 * decryption are performed.
 * ctx           OUT: Context information
 * rootKeyPath   IN: Full path of the root material file. /opt/oss/manager/etc/cipher/root.key
 * workKeyPath   IN: Full path of the work material file. /opt/oss/manager/etc/cipher/common_share.key
 */
int OssCipherInitFromFile(OSSCipherContext *ctx, const char *rootKeyPath, const char *workKeyPath);

/*
 * Release context information.
 */
void OssCipherContextCleanup(OSSCipherContext ctx);

/*
 * Decrypt the character string. The result is a character string ending with '\0'.
 * in    IN:Character string to be decrypted. The length is less than SS_CIPHER_TEXT_MAX_LEN
 * out   OUT:Decryption result. The reserved length must be at least OSS_PLAIN_TEXT_MAX_LEN
 */
int OssDecrypt(OSSCipherContext ctx, char *out, unsigned int *outl, const char *in);

#ifdef __cplusplus
}
#endif
#endif
