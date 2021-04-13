package com.huawei.flAndroid.pki;

import android.os.Build;
import android.security.keystore.KeyGenParameterSpec;

import androidx.annotation.RequiresApi;

import java.io.IOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.security.InvalidAlgorithmParameterException;
import java.security.InvalidKeyException;
import java.security.Key;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.KeyStore;
import java.security.KeyStoreException;
import java.security.NoSuchAlgorithmException;
import java.security.NoSuchProviderException;
import java.security.PrivateKey;
import java.security.PublicKey;
import java.security.Signature;
import java.security.SignatureException;
import java.security.UnrecoverableEntryException;
import java.security.UnrecoverableKeyException;
import java.security.cert.Certificate;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.security.spec.AlgorithmParameterSpec;
import java.util.Calendar;
import java.util.GregorianCalendar;

@RequiresApi(api = Build.VERSION_CODES.M)
public class PkiKeyProvider {
    static {
        Class<?> clazz;
        try {
            clazz = Class.forName("com.huawei.security.keystore.HwUniversalKeyStoreProvider");
            Method method = clazz.getMethod("install");
            method.setAccessible(true);
            method.invoke(null);

        } catch (ClassNotFoundException | NoSuchMethodException | IllegalAccessException |
                InvocationTargetException e) {
            e.printStackTrace();
        }
    }

    private volatile static PkiKeyProvider instance = null;

    // private the constructor
    private PkiKeyProvider() {
    }

    public static PkiKeyProvider getInstance() {
        if (instance == null) {
            synchronized (PkiKeyProvider.class) {
                if (instance == null) {
                    instance = new PkiKeyProvider();
                }
            }
        }
        return instance;
    }

    @RequiresApi(api = Build.VERSION_CODES.N)
    public KeyPair generatePair(String fl_id, String challenge){
        KeyPair keyPair = null;
        try {
            KeyPairGenerator keyPairGenerator = KeyPairGenerator.getInstance(PkiConsts.KEY_ALG,
                    PkiConsts.PROVIDER_NAME);
            Calendar start = new GregorianCalendar();
            Calendar end = new GregorianCalendar();
            end.add(Calendar.YEAR, 1);

            AlgorithmParameterSpec spec = new KeyGenParameterSpec.Builder(fl_id, PkiConsts.PURPOSE)
                    .setDigests(PkiConsts.DIGEST)
                    .setSignaturePaddings(PkiConsts.PADDING)
                    .setCertificateSerialNumber(BigInteger.valueOf(1337))
                    .setCertificateNotBefore(start.getTime())
                    .setCertificateNotAfter(end.getTime())
                    .setAttestationChallenge(challenge.getBytes(StandardCharsets.UTF_8))
                    .setUserAuthenticationRequired(false)
                    .build();

            keyPairGenerator.initialize(spec);
            keyPair = keyPairGenerator.generateKeyPair();
        } catch (NoSuchAlgorithmException | NoSuchProviderException | InvalidAlgorithmParameterException e) {
            e.printStackTrace();
        }
        return keyPair;
    }

    public byte[] signData(String fl_id, byte[] data) {
        byte[] signature = null;
        try {
            KeyStore ks = KeyStore.getInstance(PkiConsts.KEYSTORE_TYPE);
            ks.load(null);
            Key privateKey = ks.getKey(fl_id, null);
            if (privateKey == null) {
                return null;
            }
            Signature s = Signature.getInstance(PkiConsts.ALGORITHM, PkiConsts.PROVIDER_NAME);
            s.initSign((PrivateKey) privateKey);
            s.update(data);
            signature = s.sign();
        } catch (KeyStoreException | CertificateException | NoSuchAlgorithmException | IOException
                | UnrecoverableKeyException | NoSuchProviderException | InvalidKeyException
                | SignatureException e) {
            e.printStackTrace();
        }
        return signature;
    }

    private boolean signVerify(byte[] srcData, byte[] signData, String algorithm, X509Certificate keyCert) {
        boolean ret = false;
        try {
            PublicKey publicKey = keyCert.getPublicKey();
            Signature signature = Signature.getInstance(algorithm);
            signature.initVerify(publicKey);
            signature.update(srcData);
            ret = signature.verify(signData);
        } catch (NoSuchAlgorithmException | InvalidKeyException | SignatureException e) {
            e.printStackTrace();
        }
        return ret;
    }

    public Certificate[] getCertificateChain(String fl_id) {
        Certificate[] certificates = null;
        try {
            KeyStore keyStore = KeyStore.getInstance(PkiConsts.KEYSTORE_TYPE);
            keyStore.load(null);

            KeyStore.Entry entry = keyStore.getEntry(fl_id, null);
            if (entry == null) {
                return null;
            }

            if (!(entry instanceof KeyStore.PrivateKeyEntry)) {
                return null;
            }

            certificates = ((KeyStore.PrivateKeyEntry)entry).getCertificateChain();
            if (certificates == null) {
                return null;
            }

        } catch (IOException | CertificateException | NoSuchAlgorithmException
                | UnrecoverableEntryException | KeyStoreException e) {
            e.printStackTrace();
        }

        return certificates;
    }

}
