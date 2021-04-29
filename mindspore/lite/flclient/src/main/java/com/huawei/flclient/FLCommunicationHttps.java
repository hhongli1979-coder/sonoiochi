package com.huawei.flclient;

import com.google.flatbuffers.FlatBufferBuilder;
import mindspore.schema.RequestFLJob;
import mindspore.schema.ResponseCode;
import mindspore.schema.ResponseFLJob;
import okhttp3.*;

import javax.net.ssl.*;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.MalformedURLException;
import java.net.URL;
import java.nio.ByteBuffer;
import java.security.KeyManagementException;
import java.security.NoSuchAlgorithmException;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.util.Date;
import java.util.HashMap;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

import static com.huawei.flclient.FLParameter.TIME_OUT;

public class FLCommunicationHttps implements IFLCommunication{
    private static int timeOut;
    private static final MediaType MEDIA_TYPE_JSON = MediaType.parse("applicatiom/json;charset=utf-8");
    private OkHttpClient client;
    private static FLCommunicationHttps communication;
    private FLParameter flParameter = FLParameter.getInstance();

    private FLCommunicationHttps() {
        if (flParameter.getTimeOut() != 0)
            timeOut = flParameter.getTimeOut();
        else
            timeOut = TIME_OUT;
        client = getOkHttpClient();
    }


    private static OkHttpClient getOkHttpClient() {
        try {
            System.out.println("debug timeOut: " + timeOut);
            OkHttpClient.Builder builder = new OkHttpClient.Builder();
            builder.connectTimeout(timeOut, TimeUnit.SECONDS);
            builder.writeTimeout(timeOut, TimeUnit.SECONDS);
            builder.readTimeout(3 * timeOut, TimeUnit.SECONDS);
            builder.sslSocketFactory(SSLSocketFactoryTools.getInstance().getmSslSocketFactory(), SSLSocketFactoryTools.getInstance().getmTrustManager());
            builder.hostnameVerifier(SSLSocketFactoryTools.getInstance().getHostnameVerifier());
            return builder.build();
        } catch (Exception e) {
            e.printStackTrace();
            throw new RuntimeException(e);
        }
    }

    public static FLCommunicationHttps getInstance() {
        if (communication == null) {
            synchronized (FLCommunicationHttps.class) {
                if (communication == null) {
                    communication = new FLCommunicationHttps();
                }
            }
        }
        return communication;
    }

    public void setTimeOut(int timeOut) {
        this.timeOut = timeOut;
    }

    @Override
    public byte[] syncRequest(String url, byte[] msg) throws IOException {
        Request request = new Request.Builder()
                .url(url)
                .post(RequestBody.create(MEDIA_TYPE_JSON, msg)).build();
        System.out.println("*****************debug 1");
        Response response = this.client.newCall(request).execute();
        if (!response.isSuccessful()) {
            throw new IOException("Unexpected code " + response);
        }
        return response.body().bytes();
    }

    @Override
    public void asyncRequest(String url, byte[] msg, IAsyncCallBack callBack) throws Exception {
        Request request = new Request.Builder()
                .url(url)
                .header("Accept", "application/proto")
                .header("Content-Type", "application/proto; charset=utf-8")
                .post(RequestBody.create(MEDIA_TYPE_JSON, msg)).build();

        client.newCall(request).enqueue(new Callback() {
            IAsyncCallBack asyncCallBack = callBack;
            @Override
            public void onResponse(Call call, Response response) throws IOException {
                asyncCallBack.onResponse(response.body().bytes());
                call.cancel();
            }

            @Override
            public void onFailure(Call call, IOException e) {
                asyncCallBack.onFailure(e);
                call.cancel();
            }
        });
    }

    public static void main(String[] args) {  // todo for test
        if (false) {
            boolean useElb = false;
            String ip = "https://10.113.216.124:";
            int port = 7001;
            int serverNum = 1;
            FLParameter flParameter = FLParameter.getInstance();
            flParameter.setFlID("f6");
            flParameter.setFlName("lenet");
            FLClientStatus status;

            FLCommunicationHttps flCommunicationHttps = FLCommunicationHttps.getInstance();

            System.out.println("[startFLJob] ====================================Verify server====================================");
            String url = Common.generateUrl(useElb, ip, port, serverNum);
            System.out.println("url: " + url);

            FlatBufferBuilder builder = new FlatBufferBuilder();
            int nameOffset = builder.createString(flParameter.getFlName());
            Date date = new Date();
            long time = date.getTime();
            int timestampOffset = builder.createString(String.valueOf(time));
            int idOffset = builder.createString(flParameter.getFlID());
            int root = RequestFLJob.createRequestFLJob(builder, nameOffset, idOffset, 1, 127, timestampOffset);
            builder.finish(root);
            byte[] msg = builder.sizedByteArray();
            try {
                byte[] message = flCommunicationHttps.syncRequest(url + "/startFLJob", msg);
                System.out.println("******************syncRequest ok");
            } catch (Exception e1) {
                e1.printStackTrace();
            }

        } else {
            String trainDataset = args[0];
            String testDataset = args[1];
            String flName = args[2];
            String modelPath = args[3];
            String flID = args[4];
            String ip = args[5];
            int port = Integer.parseInt(args[6]);
            String encryptLevel = args[7];
            String earlyStopMod = args[8];
            boolean useElb = Boolean.parseBoolean(args[9]);
            int serverNum = Integer.parseInt(args[10]);
            String task = args[11];
            boolean many = false;
            System.out.println("task: " + task);
            String vocabFile = trainDataset.split(",")[1];



            // todo test
            System.out.println("[args] trainDataset: " + trainDataset);
            System.out.println("[args] testDataset: " + testDataset);
            System.out.println("[args] flName: " + flName);
            System.out.println("[args] modelPath: " + modelPath);
            System.out.println("[args] flID: " + flID);
            System.out.println("[args] ip: " + ip);
            System.out.println("[args] port: " + port);
            System.out.println("[args] encryptLevel: " + encryptLevel);
            System.out.println("[args] earlyStopMod: " + earlyStopMod);
            System.out.println("[args] task: " + task);
            System.out.println("[args] useElb: " + useElb);
            System.out.println("[args] serverNum: " + serverNum);
            System.out.println("[args] task: " + task);


            SyncFLJob syncFLJob = new SyncFLJob();
            if (task.equals("train")) {
                FLParameter flParameter = FLParameter.getInstance();
                flParameter.setTrainDataset(trainDataset);
                flParameter.setTestDataset(testDataset);
                flParameter.setFlName(flName);
                flParameter.setModelPath(modelPath);
                flParameter.setFlID(flID);
                flParameter.setIp(ip);
                flParameter.setPort(port);
                flParameter.setEncryptLevel(encryptLevel);
                flParameter.setEarlyStopMod(earlyStopMod);
                flParameter.setUseElb(useElb);
                flParameter.setServerNum(serverNum);
                syncFLJob.flJObRun();                                                  // for train in lite
            } else if (task.equals("inference")) {
                syncFLJob.modelInference(testDataset, modelPath);        // for inference in lite
            } else {
                String[] vocal = {"hello1", "hello2"};
                ByteBuffer modelPathBuf = syncFLJob.loadModelFile(modelPath);
                syncFLJob.modelInferenceSingleDataFromBuffer("hello", modelPathBuf, vocal, 1, 3);
            }
        }
    }
}

