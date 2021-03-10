
/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.huawei.flclient.cipher;

import org.bouncycastle.crypto.digests.SHA256Digest;
import org.bouncycastle.crypto.generators.PKCS5S2ParametersGenerator;
import org.bouncycastle.crypto.params.KeyParameter;
import org.bouncycastle.math.ec.rfc7748.X25519;
import org.bouncycastle.asn1.pkcs.PBKDF2Params;
import org.bouncycastle.jcajce.provider.symmetric.PBEPBKDF2;

import java.security.*;
import java.security.spec.InvalidKeySpecException;


public class KEYAgreement {
    private static final int PBKDF2_ITERATIONS = 10000;
    private static final int SALT_SIZE = 32;
    private static final int HASH_BIT_SIZE = 256;
    private static final int KEY_LEN = X25519.SCALAR_SIZE;
    private static final String KEY_DERIVATION_AL = "PBKDF2WithHmacSHA256";
    private static PBEPBKDF2.PBKDF2withSHA256 PBKDF2withSHA256;


    private SecureRandom random = new SecureRandom();

    public byte[] generatePrivateKey() {
        byte[] private_key = new byte[KEY_LEN];
        X25519.generatePrivateKey(random, private_key);
        return private_key;
    }

    public byte[] generatePublicKey(byte[] privatekey) {
        byte[] publicKey = new byte[KEY_LEN];
        X25519.generatePublicKey(privatekey, 0, publicKey, 0);
        return publicKey;
    }

    public byte[] keyAgreement(byte[] privatekey, byte[] publicKey) {
        byte[] secret = new byte[KEY_LEN];
        X25519.calculateAgreement(privatekey, 0, publicKey, 0, secret, 0);
        return secret;
    }

    public byte[] getEncryptedPassword(byte[] password, byte[] salt) {

        byte[] salt_b = new byte[SALT_SIZE];
//        KeySpec spec = new PBEKeySpec(password.toCharArray(), salt_b, PBKDF2_ITERATIONS, HASH_BIT_SIZE);
//        SecretKeyFactory f = SecretKeyFactory.getInstance(KEY_DERIVATION_AL);
//        return BaseUtil.byte2HexString(f.generateSecret(spec).getEncoded());
        PKCS5S2ParametersGenerator gen = new PKCS5S2ParametersGenerator(new SHA256Digest());
        gen.init(password, salt_b, PBKDF2_ITERATIONS);
        byte[] dk = ((KeyParameter) gen.generateDerivedParameters(HASH_BIT_SIZE)).getKey();
        return dk;
    }


    public static void main(String[] args) throws InvalidKeySpecException, NoSuchAlgorithmException {
        Security.addProvider(new org.bouncycastle.jce.provider.BouncyCastleProvider());
        KEYAgreement keyAgreement = new KEYAgreement();

        byte[] privatekey1 = keyAgreement.generatePrivateKey();
        System.out.println("privatekey1: " + BaseUtil.byte2HexString(privatekey1));

        byte[] publicKey1 = keyAgreement.generatePublicKey(privatekey1);
        System.out.println("publickey1: " + BaseUtil.byte2HexString(publicKey1));

        byte[] privatekey2 = keyAgreement.generatePrivateKey();
        System.out.println("privatekey2: " + BaseUtil.byte2HexString(privatekey2));

        byte[] publicKey2 = keyAgreement.generatePublicKey(privatekey2);
        System.out.println("publickey2: " + BaseUtil.byte2HexString(publicKey2));

        byte[] secret1 = keyAgreement.keyAgreement(privatekey2, publicKey1);
        System.out.println("secret1: " + BaseUtil.byte2HexString(secret1));

        byte[] secret2 = keyAgreement.keyAgreement(privatekey1, publicKey2);
        System.out.println("secret2: " + BaseUtil.byte2HexString(secret2));

        String secret = "9D0EB4EEBB5E1B0FFB03C2AC305C493F9B73309CA0F855FAA887E49E26F30C30";
        byte[] salt = new byte[0];
        byte[] s = keyAgreement.getEncryptedPassword(BaseUtil.hexString2ByteArray(secret), salt);
        System.out.println("final: " + BaseUtil.byte2HexString(s));
    }

}
