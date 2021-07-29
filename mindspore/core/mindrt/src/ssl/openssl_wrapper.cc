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

#include "ssl/openssl_wrapper.h"
#include <pthread.h>
#include <cstdio>
#include <climits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include "include/mindrt.hpp"
#include "utils/os_utils.h"
#include "openssl/err.h"
#include "openssl/rand.h"
#include "openssl/ssl.h"
#include "openssl/x509v3.h"
#include "decrypt/harescrypto/hares_decrypt.h"
#include "decrypt/osscrypto/osscrypto.h"
#include "securec/include/securec.h"

using mindspore::os::ENV_VAR_MAX_LENGTH;
using std::map;
using std::string;

// The global variable used to store the password of private key.
constexpr auto PASSWDLEN = 512;
char g_passwdForDecryptingPrivateKey[PASSWDLEN + 1] = {0};

constexpr int WITHOUT_DECRYPT_INDEX = 0;
constexpr int OSS_DECRYPT_INDEX = 1;
constexpr int HARES_DECRYPT_INDEX = 2;
constexpr int DEEP = 4;
constexpr int LITEBUS_ERROR_SIZE_TOO_LONG = -2;
constexpr off_t MAX_FILE_SIZE = 100 * 1024 * 1024;  // 100MB

SSL_ENVS::~SSL_ENVS() {}

SSL_ENVS::SSL_ENVS()
    : sslEnabled(false),
      verifyCert(false),
      requireCert(false),
      dptType(WITHOUT_DECRYPT),
      supportDowngrade(false),
      fetchFromEnv(true) {}

void SSL_ENVS::Init() {
  sslEnabled = false;
  verifyCert = false;
  requireCert = false;
  caDir.clear();
  caFile.clear();
  certFile.clear();
  keyFile.clear();
  dptDir.clear();
  dptRootFile.clear();
  dptComFile.clear();
  dptKFile.clear();
  dptType = WITHOUT_DECRYPT;
  supportDowngrade = false;
  fetchFromEnv = true;
}

std::mutex g_sslEnvMutex;
static SSL_ENVS *g_sslEnvs = new (std::nothrow) SSL_ENVS();

static const std::map<int, DecryptType>::value_type G_DECRYPTVALUE[] = {
  std::map<int, DecryptType>::value_type(WITHOUT_DECRYPT_INDEX, WITHOUT_DECRYPT),
  std::map<int, DecryptType>::value_type(OSS_DECRYPT_INDEX, OSS_DECRYPT),
  std::map<int, DecryptType>::value_type(HARES_DECRYPT_INDEX, HARES_DECRYPT)};

std::map<int, DecryptType> g_toDecryptType(G_DECRYPTVALUE,
                                           G_DECRYPTVALUE + sizeof(G_DECRYPTVALUE) / sizeof(G_DECRYPTVALUE[0]));

bool DecodeBoolString(const string &boolString) { return (boolString == "true" || boolString == "1"); }

DecryptType DecodeDecryptTypeString(const string &decryptTypeString) {
  int decryptValue;
  try {
    decryptValue = std::stoi(decryptTypeString);
  } catch (...) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Decode decrypt type failed.");
    return UNKNOWN_DECRYPT;
  }

  auto decryptItem = g_toDecryptType.find(decryptValue);
  if (decryptItem == g_toDecryptType.end()) {
    return UNKNOWN_DECRYPT;
  }
  return g_toDecryptType[decryptValue];
}

const char *GetSslEnv(const string &key) {
  const char *env = getenv(key.c_str());
  if (env != nullptr && strlen(env) <= ENV_VAR_MAX_LENGTH) {
    return env;
  }
  return nullptr;
}

void FetchSSLConfigFromEnvCA() {
  if (g_sslEnvs == nullptr) {
    return;
  }

  const char *sslEnabledString = GetSslEnv("LITEBUS_SSL_ENABLED");
  if (sslEnabledString != nullptr) {
    g_sslEnvs->sslEnabled = DecodeBoolString(sslEnabledString);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "sslEnabled is %d",
    //                  g_sslEnvs->sslEnabled);
  }

  const char *verifyCertString = GetSslEnv("LITEBUS_SSL_VERIFY_CERT");
  if (verifyCertString != nullptr) {
    g_sslEnvs->verifyCert = DecodeBoolString(verifyCertString);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "verifyCert is %d",
    //                  g_sslEnvs->verifyCert);
  }

  const char *requireCertString = GetSslEnv("LITEBUS_SSL_REQUIRE_CERT");
  if (requireCertString != nullptr) {
    g_sslEnvs->requireCert = DecodeBoolString(requireCertString);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "requireCert is %d",
    //                  g_sslEnvs->requireCert);
  }

  const char *caDirString = GetSslEnv("LITEBUS_SSL_CA_DIR");
  if (caDirString != nullptr) {
    g_sslEnvs->caDir = caDirString;
  }

  const char *caFileString = GetSslEnv("LITEBUS_SSL_CA_FILE");
  if (caFileString != nullptr) {
    g_sslEnvs->caFile = caFileString;
  }

  const char *caCertFileString = GetSslEnv("LITEBUS_SSL_CERT_FILE");
  if (caCertFileString != nullptr) {
    g_sslEnvs->certFile = caCertFileString;
  }

  const char *keyFileString = GetSslEnv("LITEBUS_SSL_KEY_FILE");
  if (keyFileString != nullptr) {
    g_sslEnvs->keyFile = keyFileString;
  }
}

void FetchSSLConfigFromEnvDecrypt() {
  if (g_sslEnvs == nullptr) {
    return;
  }

  const char *decryptDirString = GetSslEnv("LITEBUS_SSL_DECRYPT_DIR");
  if (decryptDirString != nullptr) {
    g_sslEnvs->dptDir = decryptDirString;
  }

  const char *decryptRootFileString = GetSslEnv("LITEBUS_SSL_DECRYPT_ROOT_FILE");
  if (decryptRootFileString != nullptr) {
    g_sslEnvs->dptRootFile = decryptRootFileString;
  }

  const char *decryptCommonFileString = GetSslEnv("LITEBUS_SSL_DECRYPT_COMMON_FILE");
  if (decryptCommonFileString != nullptr) {
    g_sslEnvs->dptComFile = decryptCommonFileString;
  }

  const char *decryptKeyFileString = GetSslEnv("LITEBUS_SSL_DECRYPT_KEY_FILE");
  if (decryptKeyFileString != nullptr) {
    g_sslEnvs->dptKFile = decryptKeyFileString;
  }

  const char *decryptTypeString = GetSslEnv("LITEBUS_SSL_DECRYPT_TYPE");
  if (decryptTypeString != nullptr) {
    g_sslEnvs->dptType = DecodeDecryptTypeString(decryptTypeString);
    //   ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "dptType is %d", g_sslEnvs->dptType);
  }
  const char *supportDowngradeString = GetSslEnv("LITEBUS_SSL_SUPPORT_DOWNGRADE");
  if (supportDowngradeString != nullptr) {
    g_sslEnvs->supportDowngrade = DecodeBoolString(supportDowngradeString);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "supportDowngrade is %d",
    //                  g_sslEnvs->supportDowngrade);
  }
}

void FetchSSLConfigFromEnv() {
  FetchSSLConfigFromEnvCA();
  FetchSSLConfigFromEnvDecrypt();

  return;
}

void SetSSLEnvsCA(const std::string &key, const std::string &value) {
  if (g_sslEnvs == nullptr) {
    return;
  }
  if (key == "LITEBUS_SSL_ENABLED") {
    g_sslEnvs->sslEnabled = DecodeBoolString(value);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "sslEnabled is %d",
    //                  g_sslEnvs->sslEnabled);
  } else if (key == "LITEBUS_SSL_VERIFY_CERT") {
    g_sslEnvs->verifyCert = DecodeBoolString(value);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "verifyCert is %d",
    //                  g_sslEnvs->verifyCert);
  } else if (key == "LITEBUS_SSL_REQUIRE_CERT") {
    g_sslEnvs->requireCert = DecodeBoolString(value);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "requireCert is %d",
    //                  g_sslEnvs->requireCert);
  } else if (key == "LITEBUS_SSL_CA_DIR") {
    g_sslEnvs->caDir = value;
  } else if (key == "LITEBUS_SSL_CA_FILE") {
    g_sslEnvs->caFile = value;
  } else if (key == "LITEBUS_SSL_CERT_FILE") {
    g_sslEnvs->certFile = value;
  } else if (key == "LITEBUS_SSL_KEY_FILE") {
    g_sslEnvs->keyFile = value;
  } else {
  }
}

void SetSSLEnvsDecrypt(const std::string &key, const std::string &value) {
  if (g_sslEnvs == nullptr) {
    return;
  }
  if (key == "LITEBUS_SSL_DECRYPT_DIR") {
    g_sslEnvs->dptDir = value;
  } else if (key == "LITEBUS_SSL_DECRYPT_ROOT_FILE") {
    g_sslEnvs->dptRootFile = value;
  } else if (key == "LITEBUS_SSL_DECRYPT_COMMON_FILE") {
    g_sslEnvs->dptComFile = value;
  } else if (key == "LITEBUS_SSL_DECRYPT_KEY_FILE") {
    g_sslEnvs->dptKFile = value;
  } else if (key == "LITEBUS_SSL_DECRYPT_TYPE") {
    g_sslEnvs->dptType = DecodeDecryptTypeString(value);
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "dptType is %d", g_sslEnvs->dptType);
  } else if (key == "LITEBUS_SSL_SUPPORT_DOWNGRADE") {
    g_sslEnvs->supportDowngrade = DecodeBoolString(value);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "supportDowngrade is %d",
    //                  g_sslEnvs->supportDowngrade);
  } else if (key == "LITEBUS_SSL_FETCH_FROM_ENV") {
    g_sslEnvs->fetchFromEnv = DecodeBoolString(value);
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "fetchFromEnv is %d",
    //                  g_sslEnvs->fetchFromEnv);
  } else {
  }
}

void SetSSLEnvs(const std::string &key, const std::string &value) {
  g_sslEnvMutex.lock();
  SetSSLEnvsCA(key, value);
  SetSSLEnvsDecrypt(key, value);
  g_sslEnvMutex.unlock();
  return;
}

void FetchSSLConfigFromMap(const std::map<std::string, std::string> &environment) {
  for (const auto &envItem : environment) {
    SetSSLEnvs(envItem.first, envItem.second);
  }
}

/**
 * The first parameter:passwd contains at most 255 characters(255 not contain terminator '\0').
 * Parameter passwd_len is [0, 512]
 */
void SetPasswdForDecryptingPrivateKey(const char *passwdKey, size_t passwdLen) {
  if ((passwdKey == nullptr) || (passwdLen > PASSWDLEN)) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "invalid parameters");
    return;
  }
  errno_t rc = strncpy_s(g_passwdForDecryptingPrivateKey, PASSWDLEN + 1, passwdKey, passwdLen);
  if (rc == EOK) {
    return;
  }
  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "strncpy_s failed, errno =%d", rc);
}

FILE *OpenDecryptKeyFile(const string &filePath) {
  char pathCheck[PATH_MAX] = {0};

  if (realpath(filePath.c_str(), pathCheck) == nullptr) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "realpath checking is error");
    return nullptr;
  }

  struct stat buf = {0};
  int rtn = stat(pathCheck, &buf);
  if (rtn != 0) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "file stat failed");
    return nullptr;
  }

  if (buf.st_size > MAX_FILE_SIZE) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "file size is too big");
    return nullptr;
  }

  return fopen(pathCheck, "r");
}

int OssDecryptInit(const SSL_ENVS &sslEnvs, OSSCipherContext *ctx, char *enkey, const unsigned int &enkeyLen) {
  mindspore::Option<std::string> canonicalRootFile = mindspore::os::RealPath(sslEnvs.dptRootFile);
  mindspore::Option<std::string> canonicalComFile = mindspore::os::RealPath(sslEnvs.dptComFile);
  mindspore::Option<std::string> canonical = mindspore::os::RealPath(sslEnvs.dptKFile);
  if (canonicalRootFile.IsNone() || canonicalComFile.IsNone() || canonical.IsNone()) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "filename length error");
    return -1;
  }

  int rtn = OssCipherInitFromFile(ctx, canonicalRootFile.Get().c_str(), canonicalComFile.Get().c_str());
  if (rtn != RTN_OK) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "OssCip err, rtn=%d", rtn);
    return -1;
  }

  FILE *f = OpenDecryptKeyFile(canonical.Get());
  if (f == nullptr) {
    OssCipherContextCleanup(*ctx);
    return -1;
  }

  if (fgets(enkey, enkeyLen - 1, f) == nullptr) {
    fclose(f);
    f = nullptr;
    OssCipherContextCleanup(*ctx);
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "fget key error.");
    return -1;
  }
  fclose(f);
  f = nullptr;
  return 0;
}

int GetPasswdOSSDecrypt(const SSL_ENVS &sslEnvs, char *passwdKey) {
  if (sslEnvs.dptKFile.empty()) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "decrypt key file err");
    return -1;
  }
  OSSCipherContext ctx = nullptr;
  char enkey[OSS_CIPHER_MAX] = {0};
  if (OssDecryptInit(sslEnvs, &ctx, enkey, OSS_CIPHER_MAX) < 0) {
    return -1;
  }

  char out[PASSWDLEN + 1] = {0};
  char *enkeyPtr = enkey;
  unsigned int toutl = (PASSWDLEN + 1);
  unsigned int *outl = &toutl;
  int rtn = OssDecrypt(ctx, out, outl, enkeyPtr);
  if (rtn != RTN_OK) {
    OssCipherContextCleanup(ctx);
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(out, PASSWDLEN + 1, 0, PASSWDLEN + 1);
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Oss err, rtn=%d", rtn);
    return -1;
  }
  errno_t rc = strncpy_s(passwdKey, PASSWDLEN + 1, out, PASSWDLEN);
  if (rc != EOK) {
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(passwdKey, PASSWDLEN + 1, 0, PASSWDLEN + 1);
    (void)memset_s(out, PASSWDLEN + 1, 0, PASSWDLEN + 1);
    OssCipherContextCleanup(ctx);
    return -1;
  }

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(out, PASSWDLEN + 1, 0, PASSWDLEN + 1);
  OssCipherContextCleanup(ctx);
  return 0;
}

int GetPasswdHARESDecrypt(const SSL_ENVS &sslEnvs, char *passwdKey) {
  if (sslEnvs.dptDir.empty()) {
    return -1;
  }

  hares::decrypt::HaresDecrypt decrypt;
  char *outPtr = new (std::nothrow) char[PASSWDLEN + 1];
  if (outPtr == nullptr) {
    return -1;
  }

  int rtn = memset_s(outPtr, PASSWDLEN + 1, 0, PASSWDLEN + 1);
  if (rtn != EOK) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "memset_s fail, return code=%d", rtn);
    delete[] outPtr;
    outPtr = nullptr;
    return -1;
  }

  mindspore::Option<std::string> canonical = mindspore::os::RealPath(sslEnvs.dptDir, CERT_FILE_LENGTH);
  if (canonical.IsNone()) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "key file length error");
    delete[] outPtr;
    outPtr = nullptr;
    return -1;
  }

  int decrpyResult = decrypt.GetPrivateKeyPwd(canonical.Get().c_str(), outPtr, PASSWDLEN, HARES_DECRYPT);
  if (decrpyResult != 0) {
    //    ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Decrypt error, decrpyResult
    //    is:%d",
    //                  decrpyResult);
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(outPtr, PASSWDLEN + 1, 0, PASSWDLEN + 1);
    delete[] outPtr;
    outPtr = nullptr;
    return -1;
  }

  errno_t rc = strncpy_s(passwdKey, PASSWDLEN + 1, outPtr, PASSWDLEN);
  if (rc != EOK) {
    // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "strncpy error, rtn =%d", rc);
    // 1. dest is valid 2. destsz equals to count and both are valid.
    // memset_s will always executes successfully.
    (void)memset_s(outPtr, PASSWDLEN + 1, 0, PASSWDLEN + 1);
    (void)memset_s(passwdKey, PASSWDLEN + 1, 0, PASSWDLEN + 1);
    delete[] outPtr;
    outPtr = nullptr;
    return -1;
  }

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(outPtr, PASSWDLEN + 1, 0, PASSWDLEN + 1);
  delete[] outPtr;
  outPtr = nullptr;
  return 0;
}

int GetPasswdForDecryptingPrivateKey(char *passwdKey, size_t passwdLen) {
  //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "get ssl parameters");
  if ((passwdKey == nullptr) || (passwdLen <= PASSWDLEN)) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "invalid parameters");
    return -1;
  }

  g_sslEnvMutex.lock();
  if (g_sslEnvs == nullptr) {
    //   ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "SSL envs hasn't been initialized
    //   yet.");
    g_sslEnvMutex.unlock();
    return -1;
  }

  SSL_ENVS sslEnvs = *g_sslEnvs;
  g_sslEnvMutex.unlock();

  switch (sslEnvs.dptType) {
    case WITHOUT_DECRYPT:
    case UNKNOWN_DECRYPT: {
      errno_t rc = strncpy_s(passwdKey, PASSWDLEN + 1, g_passwdForDecryptingPrivateKey, PASSWDLEN);
      if (rc != EOK) {
        // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "strncpy error, rtn =%d", rc);
        // 1. dest is valid 2. destsz equals to count and both are valid.
        // memset_s will always executes successfully.
        (void)memset_s(passwdKey, PASSWDLEN + 1, 0, PASSWDLEN + 1);
        return -1;
      }
      return 0;
    }
    case OSS_DECRYPT:
      return GetPasswdOSSDecrypt(sslEnvs, passwdKey);
    case HARES_DECRYPT:
      return GetPasswdHARESDecrypt(sslEnvs, passwdKey);
    default:
      return -1;
  }
}

int ClearPasswdForDecryptingPrivateKey() {
  errno_t rc = memset_s(g_passwdForDecryptingPrivateKey, PASSWDLEN + 1, 0, PASSWDLEN + 1);
  if (rc == EOK) {
    return rc;
  }

  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "memset_s failed, errno =%d", rc);
  return rc;
}

extern "C" {
void LitebusSetPasswdForDecryptingPrivateKeyC(const char *passwdKey, size_t passwdLen) {
  if ((passwdKey == nullptr) || (passwdLen > PASSWDLEN)) {
    //   ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "invalid parameters.");
    return;
  }

  errno_t rc = strncpy_s(g_passwdForDecryptingPrivateKey, PASSWDLEN + 1, passwdKey, passwdLen);
  if (rc == EOK) {
    return;
  }

  // ICTSBASE_LOG1(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "strncpy_s failed, errno = %d", rc);
  return;
}

int LitebusSetSSLEnvsC(const char *key, const char *value) {
  if ((key == nullptr) || (value == nullptr)) {
    return -1;
  }
  if (strlen(value) > ENV_VAR_MAX_LENGTH) {
    return LITEBUS_ERROR_SIZE_TOO_LONG;
  }
  SetSSLEnvs(string(key), string(value));
  return 0;
}
}

#if OPENSSL_VERSION_NUMBER < 0x10100000L
// NOTE: we must define this lock value struct in global namespace
struct CRYPTO_dynlock_value {
  std::mutex mutex;
};
#endif

namespace mindspore {
namespace openssl {

static SSL_CTX *g_sslServerCtx = nullptr;
static SSL_CTX *g_sslClientCtx = nullptr;

#if OPENSSL_VERSION_NUMBER < 0x10100000L
static std::mutex *g_mutexes = nullptr;
#endif

// Callback for OpenSSL peer certificate verification.
int VerifyCallback(int ret, X509_STORE_CTX *store) {
  if (ret != 1) {
    std::ostringstream message;
    int error = X509_STORE_CTX_get_error(store);
    const char *errorPtr = X509_verify_cert_error_string(error);
    if (errorPtr != nullptr) {
      message << "Error code is :" << std::to_string(error) << ", with message :" << errorPtr;

      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "verify err msg is %s",
      //      "%s",
      //                          message.str().c_str());
    } else {
      //      ICTSBASE_LOG_STRING(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "verify err msg is %s",
      //                          "can not get the error message");
    }
  }
  return ret;
}

#if OPENSSL_VERSION_NUMBER < 0x10100000L
void LockFun(int mode, int n, const char *file, int line) {
  auto cryptoMode = static_cast<unsigned int>(mode);
  if (cryptoMode & CRYPTO_LOCK) {
    g_mutexes[n].lock();
  } else {
    g_mutexes[n].unlock();
  }
}

uint64_t IdFun() { return ((unsigned int64_t)pthread_self()); }

CRYPTO_dynlock_value *DynCreateFun(const char *file, int line) {
  auto *value = new (std::nothrow) CRYPTO_dynlock_value();

  if (value == nullptr) {
    return nullptr;
  }

  return value;
}

void DynLockFun(int mode, CRYPTO_dynlock_value *value, const char *file, int line) {
  auto cryptoMode = static_cast<unsigned int>(mode);
  if (cryptoMode & CRYPTO_LOCK) {
    value->mutex.lock();
  } else {
    value->mutex.unlock();
  }
}

void DynKillLockFun(CRYPTO_dynlock_value *value, const char *file, int line) { delete value; }
#endif

/**
 * Clean SSL context. It is visible only to Tests with explicitly declaring this function as
 * we don't want applications changing the global ssl context on running time.
 */
void SslClean() {
  if (g_sslClientCtx != nullptr) {
    SSL_CTX_free(g_sslClientCtx);
    g_sslClientCtx = nullptr;
  }

  if (g_sslServerCtx != nullptr) {
    SSL_CTX_free(g_sslServerCtx);
    g_sslServerCtx = nullptr;
  }
}

int SslDecryptPrivateKey() {
  char out[PASSWDLEN + 1] = {0};
  if (GetPasswdForDecryptingPrivateKey(out, PASSWDLEN + 1) < 0) {
    return -1;
  }
  SetPasswdForDecryptingPrivateKey(out, PASSWDLEN);
  return 0;
}

bool SslMutualAuth(SSL_ENVS *sslEnvs, SSL_CTX *sslCtx) {
  if (sslEnvs->requireCert && !sslEnvs->verifyCert) {
    sslEnvs->verifyCert = true;
  }

  if (sslEnvs->verifyCert) {
    // Set CA file.
    if (sslEnvs->caFile.empty() || sslEnvs->caDir.empty()) {
      //      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "Couldn't load CA file and/or directory");
      return false;
    }

    // Set SSL peer verification callback.
    if (SSL_CTX_load_verify_locations(sslCtx, sslEnvs->caFile.c_str(), sslEnvs->caDir.c_str()) != 1) {
      //      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "Couldn't load CA file and/or directory");
      return false;
    }

    unsigned int mode = SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT;
    SSL_CTX_set_verify(sslCtx, mode, &VerifyCallback);
    SSL_CTX_set_verify_depth(sslCtx, DEEP);
  } else {
    SSL_CTX_set_verify(sslCtx, SSL_VERIFY_NONE, nullptr);
  }
  return true;
}

bool SslVerify(SSL_ENVS *sslEnvs, SSL_CTX *sslCtx) {
  uint64_t sslOptions = SSL_OP_NO_SSLv2 | SSL_OP_NO_SSLv3 | SSL_OP_NO_TLSv1 | SSL_OP_NO_TLSv1_1;
#if OPENSSL_VERSION_NUMBER >= 0x10100000L
#ifdef SSL_OP_NO_RENEGOTIATION
  sslOptions |= SSL_OP_NO_RENEGOTIATION;
#endif
#endif
  (void)SSL_CTX_set_options(sslCtx, sslOptions);

  // Set password
  SSL_CTX_set_default_passwd_cb_userdata(sslCtx, g_passwdForDecryptingPrivateKey);

  // For ECDHE-RSA-AES128-GCM-SHA256, set curve for ssl ctx.
  EC_KEY *ecdh = nullptr;
  ecdh = EC_KEY_new_by_curve_name(NID_X9_62_prime256v1);
  if (ecdh == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, " create curve (nistp256) fail");
    return false;
  }
  SSL_CTX_set_tmp_ecdh(sslCtx, ecdh);
  EC_KEY_free(ecdh);

  // Verify peer certificates
  if (!SslMutualAuth(sslEnvs, sslCtx)) {
    return false;
  }

  // Set certificate chain.
  if (SSL_CTX_use_certificate_chain_file(sslCtx, sslEnvs->certFile.c_str()) != 1) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Couldn't load cert file");
    return false;
  }

  // Set private key.
  if (SSL_CTX_use_PrivateKey_file(sslCtx, sslEnvs->keyFile.c_str(), SSL_FILETYPE_PEM) != 1) {
    //  ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Couldn't load key file");
    return false;
  }

  // Validate key.
  if (SSL_CTX_check_private_key(sslCtx) != 1) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
    //                  "Private key doesn't match the certificate");
    return false;
  }

  if (SSL_CTX_set_cipher_list(sslCtx, "ECDHE-RSA-AES128-GCM-SHA256") == 0) {
    //    ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "set cipher fail");
    return false;
  }

  return true;
}
/**
 * Re-configure SSL context. It is visible only to Tests with explicitly declaring this function as
 * we don't want applications changing the global ssl context on running time.
 */
bool SslInitInternal() {
  g_sslEnvMutex.lock();
  if (g_sslEnvs == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "SSL envs hasn't been initialized
    // yet.");
    g_sslEnvMutex.unlock();
    return false;
  }

  SSL_ENVS sslEnvs = *g_sslEnvs;
  g_sslEnvMutex.unlock();

  // before Re-configure, clean up all allocated structures
  SslClean();

  // Initialize OpenSSL.
  SSL_library_init();

  SSL_load_error_strings();

#if OPENSSL_VERSION_NUMBER < 0x10100000L
  // Prepare mutexes for threading callbacks.
  if (CRYPTO_num_locks() <= 0) {
    return false;
  } else {
    g_mutexes = new (std::nothrow) std::mutex[CRYPTO_num_locks()];
    if (g_mutexes == nullptr) {
      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Couldn't allocate memory for mutex.");
      return false;
    }
  }

  // Install functions for muti-thread support. In mindspore we may access SSL context in both
  // http client evloop thread and server evloop thread. Note one:CRYPTO_THREADID and associated
  // functions were introduced in OpenSSL 1.0.0  to replace (actually, deprecate) the
  // CRYPTO_set_id_callback().
  CRYPTO_set_id_callback(&IdFun);
  CRYPTO_set_locking_callback(&LockFun);
  CRYPTO_set_dynlock_create_callback(&DynCreateFun);
  CRYPTO_set_dynlock_lock_callback(&DynLockFun);
  CRYPTO_set_dynlock_destroy_callback(&DynKillLockFun);
#endif

  // create SSL Content Text for client and server
  g_sslServerCtx = SSL_CTX_new(SSLv23_server_method());
  g_sslClientCtx = SSL_CTX_new(SSLv23_client_method());

  if (g_sslServerCtx == nullptr || g_sslClientCtx == nullptr) {
    // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "Couldn't create SSL context");
    return false;
  }

  // Set the password into global var as 'g_passwdForDecryptingPrivateKey'
  if (SslDecryptPrivateKey() < 0) {
    return false;
  }

  SSL_CTX_set_mode(g_sslServerCtx, SSL_MODE_RELEASE_BUFFERS);
  SSL_CTX_set_mode(g_sslClientCtx, SSL_MODE_RELEASE_BUFFERS);

  // Set passward and certificate for SSL Context
  if (!SslVerify(&sslEnvs, g_sslServerCtx) || !SslVerify(&sslEnvs, g_sslClientCtx)) {
    return false;
  }

  return true;
}

void SslFinalize() {
  g_sslEnvMutex.lock();
  if (g_sslEnvs != nullptr) {
    g_sslEnvs->Init();
  }
  g_sslEnvMutex.unlock();
}

/**
 * it should be initialized only once in mindspore::initialize as it is not threadsafe
 */
bool SslInit() {
  if (g_sslServerCtx != nullptr || g_sslClientCtx != nullptr) {
    //   ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_WARNING, PID_LITEBUS_LOG, "ssl Ctx is already initialized");
    return true;
  }

  {
    std::lock_guard<std::mutex> lock(g_sslEnvMutex);
    if (g_sslEnvs == nullptr) {
      //   ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "g_sslEnvs initialized failed");
      return false;
    }

    if (g_sslEnvs->fetchFromEnv) {
      FetchSSLConfigFromEnv();
    }

    if (!g_sslEnvs->sslEnabled) {
      return true;
    }

    if (g_sslEnvs->keyFile.empty()) {
      //      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "SSL requires key! please set path with LITEBUS_SSL_KEY_FILE");
      return false;
    }

    if (g_sslEnvs->certFile.empty()) {
      //      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "SSL requires certificate! please set path with LITEBUS_SSL_CERT_FILE");
      return false;
    }

    if (g_sslEnvs->dptType == UNKNOWN_DECRYPT) {
      //      ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG,
      //                    "SSL requires decrypt type! please set path with LITEBUS_SSL_DECRYPT_TYPE");
      return false;
    }
  }

  // begin to config SSL context
  bool initialized = SslInitInternal();
  ClearPasswdForDecryptingPrivateKey();
  if (!initialized) {
    //   ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_ERROR, PID_LITEBUS_LOG, "SSL initialize failed");
    SslClean();
    return false;
  }
  // ICTSBASE_LOG0(ICTSBASE_LOG_COMMON_CODE, HLOG_LEVEL_INFO, PID_LITEBUS_LOG, "ssl initialized successfully");
  return true;
}

SSL_CTX *SslCtx(const bool &client) {
  if (client) {
    return g_sslClientCtx;
  } else {
    return g_sslServerCtx;
  }
}

bool IsSslEnabled() {
  g_sslEnvMutex.lock();
  if (g_sslEnvs == nullptr) {
    g_sslEnvMutex.unlock();
    return false;
  }
  bool isEnabled = g_sslEnvs->sslEnabled;
  g_sslEnvMutex.unlock();
  return isEnabled;
}

bool IsSslSupportDowngrade() {
  g_sslEnvMutex.lock();
  if (g_sslEnvs == nullptr) {
    g_sslEnvMutex.unlock();
    return false;
  }
  bool isSupportDowngrade = g_sslEnvs->supportDowngrade;
  g_sslEnvMutex.unlock();
  return isSupportDowngrade;
}
}  // namespace openssl
}  // namespace mindspore
