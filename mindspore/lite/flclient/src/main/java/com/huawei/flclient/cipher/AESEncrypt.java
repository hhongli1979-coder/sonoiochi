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

import java.io.UnsupportedEncodingException;
import javax.crypto.Cipher;
import javax.crypto.spec.IvParameterSpec;
import javax.crypto.spec.SecretKeySpec;

public class AESEncrypt {
    /** 128, 192 or 256 */
    private static final int KEY_SIZE = 256;
    private static final int ivecLen = 16;

    /** encrypt/decrypt algorithm name */
    private static final String ALGORITHM = "AES";

//    /** random generate RNG algorithm name */
//    private static final String RNG_ALGORITHM = "SHA1PRNG";

    /** algorithm/Mode/padding mode */
    private static final String CIPHER_MODE_CTR = "AES/CTR/NoPadding";
    private static final String CIPHER_MODE_CBC = "AES/CBC/PKCS5PADDING";

    private String CIPHER_MODE;

    private static final int RANDOM_LEN = KEY_SIZE / 8;

    private String ivecS = "1111111111111111";
    private byte[] ivec = ivecS.getBytes("utf-8");

    public AESEncrypt(byte[] key, byte[] ivecIn, String mode) throws UnsupportedEncodingException {
        if (key == null) {
            System.out.print("Key is null");
            return;
        }
        if (key.length != KEY_SIZE / 8) {
            System.out.print("the length of key is not correct");
            return;
        }

        if (mode.contains("CBC")) {
            CIPHER_MODE = CIPHER_MODE_CBC;
        } else if (mode.contains("CTR")) {
            CIPHER_MODE = CIPHER_MODE_CTR;
        } else {
            return;
        }
//        Random random = new Random();
//        random.GetRandomBytes(ivecIn);
        if (ivecIn == null || ivecIn.length != ivecLen) return;
        ivec = ivecIn;

    }

    public byte[] Encrypt(byte[] key, byte[] data) throws Exception {

        SecretKeySpec skeySpec = new SecretKeySpec(key, ALGORITHM);
        Cipher cipher = Cipher.getInstance(CIPHER_MODE);
        IvParameterSpec iv = new IvParameterSpec(ivec);
        cipher.init(Cipher.ENCRYPT_MODE, skeySpec, iv);
        byte[] encrypted = cipher.doFinal(data);
        String encryptResultStr = BaseUtil.byte2HexString(encrypted);

        return encrypted;
//        return new Base64().encode(encrypted);
    }

    public byte[] Encrypt_CTR(byte[] key, byte[] data) throws Exception {
        SecretKeySpec skeySpec = new SecretKeySpec(key, ALGORITHM);
        Cipher cipher = Cipher.getInstance(CIPHER_MODE);
        IvParameterSpec iv = new IvParameterSpec(ivec);
        cipher.init(Cipher.ENCRYPT_MODE, skeySpec, iv);
        byte[] encrypted = cipher.doFinal(data);
        return encrypted;
//        return new Base64().encode(encrypted);
    }

    public byte[] Decrypt(byte[] key, byte[] encryptData) throws Exception {
//        byte[] decryptFrom = BaseUtil.hexString2ByteArray(encryptData);
        SecretKeySpec skeySpec = new SecretKeySpec(key, ALGORITHM);
        Cipher cipher = Cipher.getInstance(CIPHER_MODE);
        IvParameterSpec iv = new IvParameterSpec(ivec);
        cipher.init(Cipher.DECRYPT_MODE, skeySpec, iv);
        byte[] origin = cipher.doFinal(encryptData);
        return origin;
//        return new String(origin, "utf-8");
    }

    public static void main(String[] args) throws Exception {
        String s = "ab0d";
        String k = "12345678901234561234567890123456";
        byte[] key = k.getBytes();
        byte[] data = s.getBytes();
        System.out.println(new String(data));

        byte[] ivecIn = new byte[16];
        String iv = new String();
        Random random = new Random();
        random.GetRandomBytes(ivecIn);
        AESEncrypt aesEncrypt = new AESEncrypt(key, ivecIn, "CBC");
        byte[] encryptData = aesEncrypt.Encrypt(key, data);
        System.out.println(BaseUtil.byte2HexString(encryptData));
        byte[] decryptData = aesEncrypt.Decrypt(key, encryptData);
        System.out.println(new String(decryptData, "utf-8"));

    }

}
