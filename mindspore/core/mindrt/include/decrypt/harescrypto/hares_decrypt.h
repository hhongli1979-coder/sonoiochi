/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: hares decrypt
 * Author: z00356612
 * Create: 2019-2-18
 */

#ifndef _HARES_DECRYPT_H
#define _HARES_DECRYPT_H

#include <stdint.h>
#include <stdio.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include "securec/include/securec.h"

const int SEC_OK = 0;
const int SEC_ERR = 1;
const int SEC_ERROR = -1;
const int SEC_NULL = 0;
const int SEC_NULL_PTR = 0;
const int CERT_FILE_LENGTH = 6;
#define SEC_VOID void

constexpr auto SEC_TRUE = 1;
constexpr auto SEC_FALSE = 0;
constexpr auto SEC_SUCCESS = 0;

namespace hares {
namespace decrypt {
class HaresDecrypt {
 public:
  enum DecryptType { COMMON_DECRYPT_MODE = 1, MOCA_DECRYPT_MODE = 2 };

  unsigned int GetPrivateKeyPwd(const char *privateCertKeyFilePath, char *privateKeyPwdOut,
                                unsigned int privateKeyPwdLength, const int typeId) const;

 private:
  unsigned int CheckParametersInternal(const unsigned char *inData, const unsigned int inDataLen,
                                       const unsigned int pkeyLen, const unsigned int ivLen,
                                       const unsigned char *outData, const unsigned int dataLen) const;
  unsigned int GeneratePrivateKeyPwd(const unsigned char *cryptCryptedWorkKey, unsigned int cryptCryptedWorkKeyLen,
                                     const unsigned char *cryptCryptedKeyHex, unsigned int cryptCryptedKeyHexLen,
                                     const unsigned char *cryptRandomIv, unsigned int cryptRandomIvLen,
                                     char *pszPrivateKeyPwd, unsigned int ulPrivateKeyPwdLen) const;
  unsigned int CertGetPrivateKeyPwd(const char *privateCertKeyFilePath, char *privateKeyPwdOut,
                                    unsigned int privateKeyPwdLength) const;
  unsigned int AES256DecryptWithKeyAndPadding(const unsigned char *inData, unsigned int inDataLen,
                                              const unsigned char *pkey, unsigned int pkeyLen, const unsigned char *iv,
                                              unsigned int ivLen, unsigned char *outData, unsigned int *dataLen) const;

  unsigned int Hex2String(const unsigned char phex[], const unsigned int phexLen, unsigned char *outData,
                          const unsigned int dataLen) const;
  unsigned int StringToHex(const unsigned char data[], const unsigned int dataLen, unsigned char *outHex,
                           const unsigned int hexLen) const;
  unsigned int GetEncryptLenWithKey(const unsigned int len) const;
  unsigned int GetEncryptLen(const unsigned int len) const;
  unsigned int ReadBinaryFile(const std::string &fileName, std::string &output) const;
  int Decrypt(const unsigned char *cipherText, int cipherTextLen, const unsigned char *key, const unsigned char *iv,
              unsigned char *plainText) const;
};
}  // namespace decrypt
}  // namespace hares
#endif
