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

#ifndef OPENSSL_WRAPPER_HPP
#define OPENSSL_WRAPPER_HPP

#include <map>
#include <string>
#include "openssl/err.h"
#include "openssl/ssl.h"

/**
 * A struct to store all decrypt ways
 */
enum DecryptType {
  WITHOUT_DECRYPT = 0,
  OSS_DECRYPT = 1,
  HARES_DECRYPT = 2,
  OSS_DECRYPT_3LAYERS = 3,
  UNKNOWN_DECRYPT = 100,
};

/**
 * A struct to parse all ssl envs
 */
struct SSL_ENVS {
  bool sslEnabled;
  bool verifyCert;
  bool requireCert;
  std::string caDir;
  std::string caFile;
  std::string certFile;
  std::string keyFile;
  std::string dptDir;
  std::string dptRootFile;
  std::string dptComFile;
  std::string dptKFile;
  DecryptType dptType;
  bool supportDowngrade;
  bool fetchFromEnv;

  void Init();
  SSL_ENVS();
  ~SSL_ENVS();
};

namespace mindspore {
namespace openssl {

/**
 * Initializes the global Openssl context. All input parameters are obtained
 * through the following environment variables:
 * export LITEBUS_SSL_ENABLED=1|0
 * export LITEBUS_SSL_VERIFY_CERT=1|0
 * export LITEBUS_SSL_REQUIRE_CERT=1|0
 * export LITEBUS_SSL_CA_DIR=(CA directory)
 * export LITEBUS_SSL_CA_FILE=(CA file path)
 * export LITEBUS_SSL_CERT_FILE=(certificate file)
 * export LITEBUS_SSL_KEY_FILE=(key file)
 * export LITEBUS_SSL_DECRYPT_DIR=(private key decrypt path)
 * export LITEBUS_SSL_DECRYPT_ROOT_FILE=(private key decrypt file:root file)
 * export LITEBUS_SSL_DECRYPT_COMMON_FILE=(private key decrypt file:common file)
 * export LITEBUS_SSL_DECRYPT_KEY_FILE=(private key decrypt file:key file)
 * export LITEBUS_SSL_DECRYPT_TYPE=(0|1|2)
 * export LITEBUS_SSL_SUPPORT_DOWNGRADE=1|0
 */
bool SslInit();

void SslFinalize();

/**
 * Returns global Openssl context
 */
SSL_CTX *SslCtx(const bool &client);

bool IsSslEnabled();
bool IsSslSupportDowngrade();

}  // namespace openssl
}  // namespace mindspore
#endif
