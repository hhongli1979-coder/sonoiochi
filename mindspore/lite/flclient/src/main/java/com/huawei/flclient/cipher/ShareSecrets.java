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
import java.math.BigInteger;
import java.util.BitSet;
import java.util.Random;

public class ShareSecrets {
    public final class SecretShare {
        public SecretShare(final int num, final BigInteger share) {
            this.num = num;
            this.share = share;
        }

        public int getNum() {
            return num;
        }

        public BigInteger getShare() {
            return share;
        }

        @Override
        public String toString() {
            return "SecretShare [num=" + num + ", share=" + share + "]";
        }

        private final int num;
        private final BigInteger share;
    }

    public ShareSecrets(final int k, final int n) {
        this.k = k;
        this.n = n;

        random = new Random();
    }

    public SecretShare[] split(final byte[] bytes, byte[] prime_byte) {
        BigInteger secret = BaseUtil.byteArray2BigInteger(bytes);
        final int modLength = secret.bitLength() + 1;

//        prime = new BigInteger(modLength, CERTAINTY, random);
        prime = BaseUtil.byteArray2BigInteger(prime_byte);
        final BigInteger[] coeff = new BigInteger[k - 1];

        System.out.println("Prime Number: " + prime);

        for (int i = 0; i < k - 1; i++) {
            coeff[i] = randomZp(prime);
            System.out.println("a" + (i + 1) + ": " + coeff[i]);
        }

        final SecretShare[] shares = new SecretShare[n];
        for (int i = 1; i <= n; i++) {
            BigInteger accum = secret;

            for (int j = 1; j < k; j++) {
                final BigInteger t1 = BigInteger.valueOf(i).modPow(BigInteger.valueOf(j), prime);
                final BigInteger t2 = coeff[j - 1].multiply(t1).mod(prime);

                accum = accum.add(t2).mod(prime);
            }
            shares[i - 1] = new SecretShare(i, accum);
            System.out.println("Share " + shares[i - 1]);
        }

        return shares;
    }

    public BigInteger getPrime() {
        return prime;
    }

    public BigInteger combine(final SecretShare[] shares, final byte[] prime_byte) {
        BigInteger primeNum = BaseUtil.byteArray2BigInteger(prime_byte);
        BigInteger accum = BigInteger.ZERO;
        for (int j = 0; j < k; j++) {
            BigInteger num = BigInteger.ONE;
            BigInteger den = BigInteger.ONE;

            BigInteger tmp;

            for (int m = 0; m < k; m++) {
                if (j != m) {
                    num = num.multiply(BigInteger.valueOf(shares[m].getNum())).mod(primeNum);
                    tmp = BigInteger.valueOf(shares[j].getNum()).multiply(BigInteger.valueOf(-1));
                    tmp = BigInteger.valueOf(shares[m].getNum()).add(tmp).mod(primeNum);
                    den = den.multiply(tmp).mod(primeNum);
                    //den = den.multiply(BigInteger.valueOf(shares[m].getNum()-shares[j].getNum())).mod(primeNum);
                }
            }
//            System.out.println("den: " + den + ", num: " + num + ", inv: " + den.modInverse(primeNum));
            final BigInteger value = shares[j].getShare();

            tmp = den.modInverse(primeNum);
            tmp = tmp.multiply(num).mod(primeNum);
            tmp = tmp.multiply(value).mod(primeNum);
            accum = accum.add(tmp).mod(primeNum);

//            final BigInteger tmp = value.multiply(num).multiply(den.modInverse(primeNum)).mod(primeNum);
//            accum = accum.add(tmp).mod(primeNum);

            System.out.println("value: " + value + ", tmp: " + tmp + ", accum: " + accum);
        }

        System.out.println("The secret is: " + accum);

        return accum;
    }

    private BigInteger randomZp(final BigInteger p) {
        while (true) {
            final BigInteger r = new BigInteger(p.bitLength(), random);
            if (r.compareTo(BigInteger.ZERO) > 0 && r.compareTo(p) < 0) {
                return r;
            }
        }
    }

    private BigInteger prime;

    private final int k;
    private final int n;
    private final Random random;
    private final int SECRET_MAX_LEN = 32;

    public SecretShare[] forTest() {
        String prime = "105050f579ed8935c9e6d24234e7ad08c15e4bcc4a407b10aae2a5b78e7cbcc3";
        String share_1 = "3abf082395eafc1cbc3b9488c11fe0d2dba34df1d34141398f74d5497199643b";
        String share_2 = "3db7d19abb87f82489f52cef1f436d06a31a4237b644089c5f90602266c31693";
        String share_3 = "08ea5c6570d6f417692cc9331a6aa49b5664dcd1a90856287093e2ce23c25d4f";
        byte[] prime_b = BaseUtil.hexString2ByteArray(prime);
        byte[] share_b1 = BaseUtil.hexString2ByteArray(share_1);
        byte[] share_b2 = BaseUtil.hexString2ByteArray(share_2);
        byte[] share_b3 = BaseUtil.hexString2ByteArray(share_3);
        SecretShare[] shares = new SecretShare[3];
        BigInteger b1 = BaseUtil.byteArray2BigInteger(share_b1);
        BigInteger b2 = BaseUtil.byteArray2BigInteger(share_b2);
        BigInteger b3 = BaseUtil.byteArray2BigInteger(share_b3);
        shares[0] = new SecretShare(1, b1);
        shares[1] = new SecretShare(2, b2);
        shares[2] = new SecretShare(3, b3);
        return shares;

    }

    public static void main(final String[] args) throws UnsupportedEncodingException {

        final ShareSecrets shamir = new ShareSecrets(3, 5);
//        byte[] bytes = String.valueOf("ABCDEFG").getBytes("UTF-8");
        byte[] bytes = BaseUtil.hexString2ByteArray("F46281A25C86146AD5F6723E5D31B625C1E865E2406ED2F1490479257CEA1436");
        BigInteger secret = BaseUtil.byteArray2BigInteger(bytes);

        ShareSecrets shamir2 = new ShareSecrets(3, 5);
        String primes = "238586b57e1179feb154e90ace3e1886a36714ca789702ba31fda502b2c4eab4c7";   // 32 bit
        byte[] prime_b = BaseUtil.hexString2ByteArray(primes);

        BigInteger bbb = BaseUtil.byteArray2BigInteger(prime_b);
        SecretShare[] shares = shamir.split(bytes, prime_b);
        BigInteger result = shamir2.combine(shares, prime_b);
        byte[] fin = result.toByteArray();
        String data_s = new String(fin, "utf-8");
        System.out.println("The combine secret is: " + BaseUtil.byte2HexString(BaseUtil.BigInteger2byteArray(result)));
        System.out.println("The secret is: " + data_s);
    }
}

