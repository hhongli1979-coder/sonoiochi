/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: set ssl env
 * Author: z00356612
 * Create: 2019-1-2
 */

#ifndef __LITEBUS_SET_ENV_API_HPP__
#define __LITEBUS_SET_ENV_API_HPP__

#ifdef __cplusplus
#include <string>

int GetPasswdForDecryptingPrivateKey(char *passwdKey, size_t passwdLen);

extern "C" {
#endif

void LitebusSetPasswdForDecryptingPrivateKeyC(char *passwdKey, size_t passwdLen);
int LitebusSetSSLEnvsC(const char *key, const char *value);

#ifdef __cplusplus
}
#endif

#endif
