package com.huawei.flAndroid.pki;

import android.os.Build;
import android.security.keystore.KeyProperties;

import androidx.annotation.RequiresApi;

@RequiresApi(api = Build.VERSION_CODES.M)
public class PkiConsts {

    public static final String KEY_ALG = KeyProperties.KEY_ALGORITHM_RSA;

    public static final int PURPOSE = KeyProperties.PURPOSE_SIGN | KeyProperties.PURPOSE_VERIFY;

    public static final String DIGEST = KeyProperties.DIGEST_SHA256;

    public static final String PADDING = KeyProperties.SIGNATURE_PADDING_RSA_PSS;

    public static final String PROVIDER_NAME = "HwUniversalKeyStoreProvider";

    public static final String KEYSTORE_TYPE = "HwKeyStore";

    public static final String ALGORITHM = "SHA256withRSA/PSS";

}
