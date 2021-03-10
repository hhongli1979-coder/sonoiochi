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

import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.List;

public class Random {
    /**
     * random generate RNG algorithm name
     */
    private static final String RNG_ALGORITHM = "SHA1PRNG";

    private static final int RANDOM_LEN = 128 / 8;

    public void GetRandomBytes(byte[] secret) {
        try {
            SecureRandom secureRandom = SecureRandom.getInstance("SHA1PRNG");
            secureRandom.nextBytes(secret);
//            secureRandom.nextFloat();
        } catch (NoSuchAlgorithmException e) {
            e.printStackTrace();
        }

    }

    public void RandomAESCTR(List<Float> noise, int length, byte[] seed) throws Exception {
        int intv = Integer.SIZE / 8;
        int size = length * intv;
        byte[] data = new byte[size];
        for (int i = 0; i < size; i++) {
            data[i] = 0;
        }

        byte[] ivec = new byte[RANDOM_LEN];
        AESEncrypt aesEncrypt = new AESEncrypt(seed, ivec, "CTR");
        byte[] encrypt_ctr = aesEncrypt.Encrypt_CTR(seed, data);
        for (int i = 0; i < length; i++) {
            int[] sub = new int[intv];
            for (int j = 0; j < 4; j++) {
                sub[j] = (int) encrypt_ctr[i * intv + j] & 0xff;
            }
            int sub_i = byte2int(sub, 4);

            Float f = Float.valueOf(Float.valueOf(sub_i) / Integer.MAX_VALUE);
            noise.add(f);
        }
    }

    public static int byte2int(int[] data, int n) {
        switch (n) {
            case 1:
                return (int) data[0];
            case 2:
                return (int) (data[0] & 0xff) | (data[1] << 8 & 0xff00);
            case 3:
                return (int) (data[0] & 0xff) | (data[1] << 8 & 0xff00) | (data[2] << 16 & 0xff0000);
            case 4:
                return (int) (data[0] & 0xff) | (data[1] << 8 & 0xff00) | (data[2] << 16 & 0xff0000)
                        | (data[3] << 24 & 0xff000000);
            default:
                return 0;
        }
    }

    public static void main(String[] args) throws Exception {

        List<Float> noise = new ArrayList<>();
        byte[] key = new byte[32];
        for (int i = 0; i < 32; i++) {
            key[i] = '\001';
            System.out.print(key[i] + " ");
        }
        System.out.print('\n');

        Random random = new Random();
        random.RandomAESCTR(noise, 10, key);
        for (Float f : noise) {
            System.out.print(f);
            System.out.print(" ");
        }
        System.out.print('\n');
        noise.clear();

        //        random.GetRandomBytes(key);
        random.RandomAESCTR(noise, 10, key);
        for (Float f : noise) {
            System.out.print(f);
            System.out.print(" ");
        }
        System.out.print('\n');

        byte[] secret;
//        secret = new byte[RANDOM_LEN+1];

        secret = new byte[]{'0', '\0', '1'};
        int len = secret.length;
        System.out.println(len);

        random.GetRandomBytes(secret);

        for (byte j : secret) {
            System.out.println(j);
        }

    }
}


