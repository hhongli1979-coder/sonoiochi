/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: hares decrypt
 * Author: z00356612
 * Create: 2019-2-18
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstddef>
#include "securec/include/securec.h"
#include "decrypt/harescrypto/hares_decrypt.h"

#include "openssl/evp.h"
#include "openssl/aes.h"

#define HELPER_RELEASE_ARRAY(p) \
  {                             \
    if ((p) != nullptr) {       \
      delete[](p);              \
      (p) = nullptr;            \
    }                           \
  }

const std::string KRFILE_NAME = "rfile";
const std::string KMFILE_NAME = "mfile";
const std::string KIFILE_NAME = "ifile";
const std::string KWFILE_NAME = "wfile";

const unsigned int BLOCK_SIZE = 2;
const unsigned int ENCRYPT_PADDING = 16;

constexpr auto PRIVATE_KEY_ENHANCE_RANDOM_STR_LEN = 64;
constexpr auto PRIVATE_KEY_ENHANCE_START_INDEX = 10;
constexpr auto PRIVATE_KEY_ENHANCE_MATERIAL_LEN = 32;
constexpr auto PRIVATE_KEY_ENHANCE_PBKDF2_ITER = 5000;
constexpr auto MAX_IN_DATA_LEN = 0x4FFFFFFF;

constexpr auto MATERIAL_FILE_OPEN_FAILED = 0xFFFFFF00;
constexpr auto MATERIAL_FILE_LEN_INVALID = 0xFFFFFF01;
constexpr auto MATERIAL_FILE_MALLOC_FAILED = 0xFFFFFF02;
constexpr auto MATERIAL_FILE_READ_FAILED = 0xFFFFFF03;
constexpr auto HEX_TO_STR_PARA_NULL = 0xFFFFFF04;
constexpr auto HEX_TO_STR_PARA_INVALID = 0xFFFFFF05;
constexpr auto AES256_DECRYPT_PARA_NULL = 0xFFFFFF06;
constexpr auto AES256_DECRYPT_PARA_INVALID = 0xFFFFFF07;
constexpr auto AES256_DECRYPT_PARA_OVER_MAX_LEN = 0xFFFFFF08;
constexpr auto AES256_DECRYPT_MALLOC_FAILED = 0xFFFFFF09;
constexpr auto CERT_GET_PRIVATE_PWD_PARA_NULL = 0xFFFFFF0A;
constexpr auto CERT_GET_PRIVATE_PWD_BUFFER_SHORT = 0xFFFFFF0B;
constexpr auto CERT_GET_PRIVATE_PWD_COPY_FAILED = 0xFFFFFF0C;

constexpr auto STR_TO_HEX_PARA_NULL = 0xFFFFFF0D;
constexpr auto STR_TO_HEX_PARA_INVALID = 0xFFFFFF0E;
constexpr auto STR_TO_HEX_MALLOC_FAILED = 0xFFFFFF0F;
constexpr auto STR_TO_HEX_MEMCOPY_FAILED = 0xFFFFFF10;

constexpr auto EXEC_OK = 0;

using namespace hares::decrypt;
namespace hares {
namespace decrypt {
int HaresDecrypt::Decrypt(const unsigned char *ciphertext, int ciphertext_len, const unsigned char *key,
                          const unsigned char *iv, unsigned char *plaintext) const {
  EVP_CIPHER_CTX *ctx;

  int len;
  int plaintextLen;

  ctx = EVP_CIPHER_CTX_new();
  (void)EVP_CIPHER_CTX_set_padding(ctx, 1);

  (void)EVP_DecryptInit_ex(ctx, EVP_aes_256_cbc(), nullptr, key, iv);
  (void)EVP_DecryptUpdate(ctx, plaintext, &len, ciphertext, ciphertext_len);
  plaintextLen = len;

  (void)EVP_DecryptFinal_ex(ctx, plaintext + len, &len);
  plaintextLen += len;

  EVP_CIPHER_CTX_free(ctx);

  return plaintextLen;
}

unsigned int HaresDecrypt::ReadBinaryFile(const std::string &filename, std::string &output) const {
  std::fstream f;
  f.open(filename.c_str(), std::fstream::in | std::fstream::binary);
  if (!f.is_open()) {
    return MATERIAL_FILE_OPEN_FAILED;
  }

  (void)f.seekg(0, std::fstream::end);
  int length = f.tellg();
  (void)f.seekg(0, std::fstream::beg);

  if (length <= 0) {
    f.close();
    return MATERIAL_FILE_LEN_INVALID;
  }

  char *buf = new (std::nothrow) char[length];
  if (buf == nullptr) {
    f.close();
    return MATERIAL_FILE_MALLOC_FAILED;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(buf, length, 0, length);
  (void)f.read(buf, length);
  f.close();

  output = std::string(buf, length);
  if (buf != nullptr) {
    HELPER_RELEASE_ARRAY(buf);
  }
  return EXEC_OK;
}

// Original encrypt len calculation method
unsigned int HaresDecrypt::GetEncryptLen(const unsigned int len) const {
  return (len / ENCRYPT_PADDING + 1) * ENCRYPT_PADDING;
}

unsigned int HaresDecrypt::GetEncryptLenWithKey(const unsigned int len) const {
  return GetEncryptLen(len) * BLOCK_SIZE;
}

unsigned int HaresDecrypt::Hex2String(const unsigned char phex[], const unsigned int phex_len, unsigned char *outData,
                                      const unsigned int dataLen) const {
  if (phex == nullptr) {
    return HEX_TO_STR_PARA_NULL;
  }

  if (outData == nullptr) {
    return HEX_TO_STR_PARA_NULL;
  }

  if (phex_len > dataLen * BLOCK_SIZE) {
    return HEX_TO_STR_PARA_INVALID;
  }

  for (unsigned int i = 0; i < phex_len / BLOCK_SIZE; i++) {
    std::stringstream ss;
    ss << std::hex << phex[i * BLOCK_SIZE] << phex[i * BLOCK_SIZE + 1];
    int val;
    ss >> val;
    outData[i] = (unsigned char)val;
  }
  return EXEC_OK;
}

unsigned int HaresDecrypt::StringToHex(const unsigned char data[], const unsigned int dataLen, unsigned char *out_hex,
                                       const unsigned int hex_len) const {
  if (data == nullptr) {
    return STR_TO_HEX_PARA_NULL;
  }

  if (out_hex == nullptr) {
    return STR_TO_HEX_PARA_NULL;
  }

  if (dataLen > hex_len / BLOCK_SIZE) {
    return STR_TO_HEX_PARA_INVALID;
  }

  unsigned int pout_data_len = dataLen * BLOCK_SIZE + 1;
  char *pout_data = new (std::nothrow) char[pout_data_len];
  if (pout_data == nullptr) {
    return STR_TO_HEX_MALLOC_FAILED;
  }

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(pout_data, pout_data_len, 0, pout_data_len);
  for (unsigned int i = 0; i < dataLen; ++i) {
    if (snprintf_s(&pout_data[i * BLOCK_SIZE], BLOCK_SIZE + 1, BLOCK_SIZE + 1, "%02X", data[i]) == -1) {
      // 1. dest is valid 2. destsz equals to count and both are valid.
      // memset_s will always executes successfully.
      (void)memset_s(pout_data, pout_data_len, 0, pout_data_len);
      HELPER_RELEASE_ARRAY(pout_data);
      pout_data = nullptr;
      return STR_TO_HEX_MEMCOPY_FAILED;
    }
  }

  std::string result = std::string((const char *)pout_data, pout_data_len - 1);
  HELPER_RELEASE_ARRAY(pout_data);
  pout_data = nullptr;
  errno_t rc = memcpy_s(out_hex, hex_len, result.c_str(), result.length());
  if (rc != EOK) {
    return STR_TO_HEX_MEMCOPY_FAILED;
  }

  return EXEC_OK;
}

unsigned int HaresDecrypt::CheckParametersInternal(const unsigned char *inData, const unsigned int inDataLen,
                                                   const unsigned int pkeyLen, const unsigned int ivLen,
                                                   const unsigned char *outData, const unsigned int dataLen) const {
  if (inDataLen > MAX_IN_DATA_LEN || pkeyLen > MAX_IN_DATA_LEN || ivLen > MAX_IN_DATA_LEN) {
    return AES256_DECRYPT_PARA_OVER_MAX_LEN;
  }

  if (outData == nullptr) {
    return AES256_DECRYPT_PARA_NULL;
  }

  if ((inData == nullptr) || (inDataLen == 0)) {
    return AES256_DECRYPT_PARA_INVALID;
  }

  unsigned int cipherLen = GetEncryptLenWithKey(dataLen);
  if (cipherLen < inDataLen) {
    return AES256_DECRYPT_PARA_INVALID;
  }

  return EXEC_OK;
}

unsigned int HaresDecrypt::AES256DecryptWithKeyAndPadding(const unsigned char *inData, unsigned int inDataLen,
                                                          const unsigned char *pkey, unsigned int pkeyLen,
                                                          const unsigned char *iv, unsigned int ivLen,
                                                          unsigned char *outData, unsigned int *dataLen) const {
  unsigned int ret = CheckParametersInternal(inData, inDataLen, pkeyLen, ivLen, outData, *dataLen);
  if (ret != EXEC_OK) {
    return ret;
  }

  // get key
  unsigned char *keyData = new (std::nothrow) unsigned char[pkeyLen];
  if (keyData == nullptr) {
    return AES256_DECRYPT_MALLOC_FAILED;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(keyData, pkeyLen, 0, pkeyLen);
  ret = Hex2String(pkey, pkeyLen, keyData, pkeyLen);
  if (ret != EXEC_OK) {
    HELPER_RELEASE_ARRAY(keyData);
    return ret;
  }

  // get iv
  unsigned char *ivData = new (std::nothrow) unsigned char[ivLen];
  if (ivData == nullptr) {
    HELPER_RELEASE_ARRAY(keyData);
    return AES256_DECRYPT_MALLOC_FAILED;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(ivData, ivLen, 0, ivLen);
  ret = Hex2String(iv, ivLen, ivData, ivLen);
  if (ret != EXEC_OK) {
    HELPER_RELEASE_ARRAY(keyData);
    HELPER_RELEASE_ARRAY(ivData);
    return ret;
  }

  // decrypt
  unsigned int decryptLen = inDataLen / BLOCK_SIZE;
  unsigned char *decryptText = new (std::nothrow) unsigned char[decryptLen];
  if (decryptText == nullptr) {
    HELPER_RELEASE_ARRAY(keyData);
    HELPER_RELEASE_ARRAY(ivData);
    return AES256_DECRYPT_MALLOC_FAILED;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(decryptText, decryptLen, 0, decryptLen);
  ret = Hex2String(inData, inDataLen, decryptText, decryptLen);
  if (ret != EXEC_OK) {
    HELPER_RELEASE_ARRAY(keyData);
    HELPER_RELEASE_ARRAY(ivData);
    HELPER_RELEASE_ARRAY(decryptText);
    return ret;
  }

  int outLen = Decrypt(decryptText, decryptLen, keyData, ivData, outData);

  outData[outLen] = '\0';
  *dataLen = outLen;

  HELPER_RELEASE_ARRAY(keyData);
  HELPER_RELEASE_ARRAY(ivData);
  HELPER_RELEASE_ARRAY(decryptText);
  return ret;
}

unsigned int HaresDecrypt::GeneratePrivateKeyPwd(const unsigned char *cryptCryptedWorkKey,
                                                 unsigned int cryptCryptedWorkKeyLen,
                                                 const unsigned char *cryptCryptedKeyHex,
                                                 unsigned int cryptCryptedKeyHexLen, const unsigned char *cryptRandomIv,
                                                 unsigned int cryptRandomIvLen, char *pszPrivateKeyPwd,
                                                 unsigned int ulPrivateKeyPwdLen) const {
  // openssl end
  unsigned int outDataLen = cryptCryptedWorkKeyLen;
  char outData[outDataLen];
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(outData, outDataLen, 0, outDataLen);

  unsigned int ulDecryptResult = AES256DecryptWithKeyAndPadding(
    cryptCryptedWorkKey, cryptCryptedWorkKeyLen, cryptCryptedKeyHex, cryptCryptedKeyHexLen, cryptRandomIv,
    cryptRandomIvLen, (unsigned char *)outData, &outDataLen);
  if (ulDecryptResult != EXEC_OK) {
    return ulDecryptResult;
  }

  if (outDataLen > ulPrivateKeyPwdLen) {
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(outData, outDataLen, 0, outDataLen);
    return CERT_GET_PRIVATE_PWD_BUFFER_SHORT;
  }

  errno_t ret = memcpy_s(pszPrivateKeyPwd, ulPrivateKeyPwdLen, outData, outDataLen);
  if (ret != EOK) {
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(outData, outDataLen, 0, outDataLen);
    return CERT_GET_PRIVATE_PWD_COPY_FAILED;
  }

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(outData, outDataLen, 0, outDataLen);
  return EXEC_OK;
}

unsigned int HaresDecrypt::CertGetPrivateKeyPwd(const char *pszPrivateKeyMaterialPath, char *pszPrivateKeyPwd,
                                                unsigned int ulPrivateKeyPwdLen) const {
  std::string cryptRandomStr;
  std::string cryptMaterial;
  std::string cryptRandomIv;
  std::string cryptCryptedWorkKey;

  if (pszPrivateKeyMaterialPath == nullptr || pszPrivateKeyPwd == nullptr) {
    return CERT_GET_PRIVATE_PWD_PARA_NULL;
  }
  std::string privateKeyMaterialPath = std::string(pszPrivateKeyMaterialPath) + "/";
  std::string krfilePath = privateKeyMaterialPath + KRFILE_NAME;
  std::string kmfilePath = privateKeyMaterialPath + KMFILE_NAME;
  std::string kifilePath = privateKeyMaterialPath + KIFILE_NAME;
  std::string kwfilePath = privateKeyMaterialPath + KWFILE_NAME;
  if (ReadBinaryFile(krfilePath, cryptRandomStr) != EXEC_OK || ReadBinaryFile(kmfilePath, cryptMaterial) != EXEC_OK ||
      ReadBinaryFile(kifilePath, cryptRandomIv) != EXEC_OK ||
      ReadBinaryFile(kwfilePath, cryptCryptedWorkKey) != EXEC_OK) {
    return MATERIAL_FILE_READ_FAILED;
  }
  std::string cryptMaterialUsePart =
    cryptMaterial.substr(PRIVATE_KEY_ENHANCE_START_INDEX, PRIVATE_KEY_ENHANCE_MATERIAL_LEN);
  unsigned char cryptCryptedKeyOpenssl[PRIVATE_KEY_ENHANCE_RANDOM_STR_LEN] = {0};
  unsigned int retValue = PKCS5_PBKDF2_HMAC(
    cryptRandomStr.c_str(), cryptRandomStr.length(),
    reinterpret_cast<unsigned char *>(const_cast<char *>(cryptMaterialUsePart.c_str())), cryptMaterialUsePart.length(),
    PRIVATE_KEY_ENHANCE_PBKDF2_ITER, EVP_sha256(), PRIVATE_KEY_ENHANCE_RANDOM_STR_LEN, cryptCryptedKeyOpenssl);

  if (retValue == SEC_SUCCESS) {
    return retValue;
  }

  unsigned char cryptCryptedKeyHex[PRIVATE_KEY_ENHANCE_RANDOM_STR_LEN * BLOCK_SIZE] = {0};
  retValue =
    StringToHex(cryptCryptedKeyOpenssl, sizeof(cryptCryptedKeyOpenssl), cryptCryptedKeyHex, sizeof(cryptCryptedKeyHex));
  if (retValue != EXEC_OK) {
    return retValue;
  }

  return GeneratePrivateKeyPwd((const unsigned char *)cryptCryptedWorkKey.c_str(), cryptCryptedWorkKey.size(),
                               (const unsigned char *)cryptCryptedKeyHex, sizeof(cryptCryptedKeyHex),
                               (const unsigned char *)cryptRandomIv.c_str(), cryptRandomIv.size(), pszPrivateKeyPwd,
                               ulPrivateKeyPwdLen);
}

unsigned int HaresDecrypt::GetPrivateKeyPwd(const char *privateCertKeyFilePath, char *privatePwdKeyOut,
                                            unsigned int privatePwdKeyLength, const int typeId) const {
  if (typeId == static_cast<int>(HaresDecrypt::MOCA_DECRYPT_MODE)) {
    return CertGetPrivateKeyPwd(privateCertKeyFilePath, privatePwdKeyOut, privatePwdKeyLength);
  } else {
    return CERT_GET_PRIVATE_PWD_COPY_FAILED;
  }
}
}  // namespace decrypt
}  // namespace hares
