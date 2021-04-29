package com.huawei.flclient;

import javax.net.ssl.*;
import java.io.FileInputStream;
import java.io.InputStream;
import java.security.*;
import java.security.cert.CertificateException;
import java.security.cert.CertificateFactory;
import java.security.cert.X509Certificate;

public class SSLSocketFactoryTools {
    private FLParameter flParameter = FLParameter.getInstance();
    //证书
    private X509Certificate x509Certificate;
    //需要配置给ok的SSLSocketFactory
    private SSLSocketFactory sslSocketFactory;
    private SSLContext sslContext;

    //证书管理者
    private MyTrustManager myTrustManager;

    private static SSLSocketFactoryTools instance;

    private SSLSocketFactoryTools() {
        initSslSocketFactory();
    }

    private  void initSslSocketFactory(){
        try {
            sslContext = SSLContext.getInstance("TLS");
            //从assets文件夹下根据证书名字读取证书,变成一个可用的证书对象
            x509Certificate = readCert(flParameter.getCertPath());
            //校验服务端和本地证书是否一致
            myTrustManager = new MyTrustManager(x509Certificate);
            //初始化必要的对象,固定格式直接使用即可
            sslContext.init(null, new TrustManager[]{
                    myTrustManager
            }, new java.security.SecureRandom());
            sslSocketFactory = sslContext.getSocketFactory();

        } catch (Exception e) {
            e.printStackTrace();
        }
    }


    public static SSLSocketFactoryTools getInstance() {
        if (instance == null) {
            instance=new SSLSocketFactoryTools();
        }
        return instance;
    }

    /**
     * 根据asset下证书的名字取出证书,然后变成流,在变成证书对象
     */
    public  X509Certificate readCert(String assetName) {
        InputStream inputStream = null;
        try {
            inputStream = new FileInputStream(assetName);
        } catch (Exception e) {
            e.printStackTrace();
            return null;
        }
        X509Certificate cert = null;
        try {
            CertificateFactory cf = CertificateFactory.getInstance("X.509");
            cert = (X509Certificate) cf.generateCertificate(inputStream);

//          //JAVA程序中显示证书指定信息
//            System.out.println("输出证书信息:"+ inputStream.toString());
//            System.out.println("版本号:"+cert.getVersion());
//            System.out.println("序列号:"+cert.getSerialNumber().toString(16));
//            System.out.println("主体名："+cert.getSubjectDN());
//            System.out.println("签发者："+cert.getIssuerDN()) ;
//            System.out.println("not before："+cert.getNotBefore());
//            System.out.println("not after："+cert.getNotAfter());
//            System.out.println("签名算法："+cert.getSigAlgName());
//            byte [] sig = cert.getSignature();//签名值
//            System.out.println("签名值："+ new String(sig));
//            PublicKey pk = cert.getPublicKey();
//            byte [] pkenc = pk.getEncoded();
//            System.out.println("公钥");
//            for (byte b : pkenc)
//                System.out.print(b + ",");
//            System.out.println();
        } catch (Exception e) {
            e.printStackTrace();
        } finally {
            try {
                if (inputStream != null) {
                    inputStream.close();
                }
            } catch (Throwable ex) {
            }
        }

        return cert;
    }

    public HostnameVerifier getHostnameVerifier() {
        return hostnameVerifier;
    }

    public SSLSocketFactory getmSslSocketFactory() {
        return sslSocketFactory;
    }

    public MyTrustManager getmTrustManager() {
        return myTrustManager;
    }

    /**
     * 实现了 X509TrustManager
     * 通过此类中的 checkServerTrusted 方法来确认服务器证书是否正确
     */
    private static final class MyTrustManager implements X509TrustManager {
        X509Certificate cert;

        MyTrustManager(X509Certificate cert) {
            this.cert = cert;
        }

        @Override// 我们在客户端只做服务器端证书校验。
        public void checkClientTrusted(X509Certificate[] chain, String authType) throws CertificateException {
        }

        /**
         * @param chain 服务端返回的证书数组,因为服务器可能有多个https证书,我们在这里的
         *              逻辑就是拿到第一个证书,然后和本地证书判断,如果不一致,异常!!!
         */
        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            for (X509Certificate cert : chain) {

                // Make sure that it hasn't expired.
                cert.checkValidity();

                // Verify the certificate's public key chain.
                try {
                    cert.verify(((X509Certificate) this.cert).getPublicKey());
                } catch (NoSuchAlgorithmException e) {
                    e.printStackTrace();
                } catch (InvalidKeyException e) {
                    e.printStackTrace();
                } catch (NoSuchProviderException e) {
                    e.printStackTrace();
                } catch (SignatureException e) {
                    e.printStackTrace();
                }
            }
        }

        @Override
        public X509Certificate[] getAcceptedIssuers() {
//            return new java.security.cert.X509Certificate[]{};
            return new java.security.cert.X509Certificate[0];
        }
    }

    /**
     * 服务器域名验证,拿到请求接口的域名和本地配的域名进行比较,如果一样返回True
     */
    private final HostnameVerifier hostnameVerifier = new HostnameVerifier() {
        @Override
        public boolean verify(String hostname, SSLSession session) {
            System.out.println("[SSLSocketFactoryTools] server hostname: " + flParameter.getHostName());
            System.out.println("[SSLSocketFactoryTools] client request hostname: " + hostname);
            return hostname.equals(flParameter.getHostName());
        }
    };

}
