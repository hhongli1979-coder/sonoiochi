package com.huawei.flclient;
import com.google.flatbuffers.FlatBufferBuilder;
import mindspore.schema.FeatureMap;
import mindspore.schema.RequestUpdateModel;

import java.nio.ByteBuffer;
import java.util.*;

public class SecureProtocol {
    private String fl_id;
    private int iteration;
    private String ip;
    private Map<String,String> urls = new HashMap<String, String>();
    private boolean ifAsync;
    private boolean use_elb;
    private int port;
    private int serverNum;
    private CipherClient cipher;
    private FLClientStatus status;
    private float[] featureMask;

    public FLClientStatus getStatus() {
        return status;
    }

    public float[] getFeatureMask() {
        return featureMask;
    }

    public SecureProtocol(){}

    public void setPWParameter(String fl_id, int iter, String ip, int port, int minSecretNum, byte[] prime, int featureSize, boolean ifAsync, boolean use_elb, int serverNum) {
        this.fl_id = fl_id;
        this.iteration = iter;
        this.ip = ip;
        this.ifAsync = ifAsync;
        this.use_elb = use_elb;
        this.port = port;
        this.serverNum = serverNum;

        this.cipher = new CipherClient(fl_id, iteration, ip, port, minSecretNum, prime, featureSize, ifAsync, use_elb, serverNum);
    }


    public String getNextRequestTime() {
        return cipher.getNextRequestTime();
    }

    public FLClientStatus pwCreateMask() {
        System.out.println("[PairWiseMask] ==============request fl_id: "+fl_id+"==============");
        // round 0
        status = cipher.exchangeKeys();
        System.out.println("[Encrypt] ============= RequestExchangeKeys+GetExchangeKeys response: "+status+"============");
        if (status != FLClientStatus.SUCCESS) {
            return status;
        }
        // round 1
        try {
            status = cipher.shareSecrets();
            System.out.println("[Encrypt] =============RequestShareSecrets+GetShareSecrets response: "+status+"=============");
        } catch (Exception e) {
            e.printStackTrace();
            status = FLClientStatus.FAILED;
        }
        if (status != FLClientStatus.SUCCESS) {
            return status;
        }
        // round2
        try {
            featureMask = cipher.doubleMaskingWeight();
            System.out.println("[Encrypt] =============Create double feature mask: SUCCESS=============");
        } catch (Exception e) {
            e.printStackTrace();
            status = FLClientStatus.FAILED;
        }
        return status;
    }

    public int[] microPwMaskModel(FlatBufferBuilder builder) {
        System.out.println("[Encrypt] feature mask size: "+featureMask.length);
        // get feature map
        Train train = Train.getInstance();
        Map<String, float[]> map = train.deserializeFeatureMap();
        int featureSize = map.size();
        int[] featuresMap = new int[featureSize];
        int i = 0;
        int maskIndex = 0;
        Iterator<String> iterator = map.keySet().iterator();
        while (iterator.hasNext()) {
            String key = iterator.next();
            float[] data = map.get(key);
            System.out.println("[Encrypt] feature name: " + key + " feature size: " + data.length);
            for (int j = 0; j < data.length; j++) {
                float rawData = data[j];
                float maskData = rawData + featureMask[maskIndex];
                maskIndex += 1;
                data[j] = maskData;
                if (j <= 10) {
                    System.out.print("[Encrypt] ");
                    System.out.print("the feature before mask: " + rawData);
                    System.out.print("  the mask: " + featureMask[maskIndex-1]);
                    System.out.print("  the feature after mask: " + data[j]);
                    System.out.println();
                }

            }
            int featureName = builder.createString(key);
            int weight = FeatureMap.createDataVector(builder, data);
            int featureMap = FeatureMap.createFeatureMap(builder, featureName, weight);
            featuresMap[i] = featureMap;
            i += 1;
        }
        return featuresMap;
    }


    public int[] pwMaskModel(FlatBufferBuilder builder, String modelName) {
        System.out.println("[Encrypt] feature mask size: "+featureMask.length);
        // get feature map
        LiteTrain liteTrain = LiteTrain.getInstance();
        Map<String, float[]> map = liteTrain.deserializeFeatureMap(modelName);
        int featureSize = map.size();
        int[] featuresMap = new int[featureSize];
        int i = 0;
        int maskIndex = 0;
        Iterator<String> iterator = map.keySet().iterator();
        while (iterator.hasNext()) {
            String key = iterator.next();
            float[] data = map.get(key);
            System.out.println("[Encrypt] feature name: " + key + " feature size: " + data.length);
            for (int j = 0; j < data.length; j++) {
                float rawData = data[j];
                float maskData = rawData + featureMask[maskIndex];
                maskIndex += 1;
                data[j] = maskData;
                if (j <= 10) {
                    System.out.print("[Encrypt] ");
                    System.out.print("the feature before mask: " + rawData);
                    System.out.print("  the mask: " + featureMask[maskIndex-1]);
                    System.out.print("  the feature after mask: " + data[j]);
                    System.out.println();
                }

            }
            int featureName = builder.createString(key);
            int weight = FeatureMap.createDataVector(builder, data);
            int featureMap = FeatureMap.createFeatureMap(builder, featureName, weight);
            featuresMap[i] = featureMap;
            i += 1;
        }
        return featuresMap;
    }


    public void pwMaskModelOld(FlatBufferBuilder builder) {
        System.out.println("[Encrypt] feature mask size: "+featureMask.length);
        ByteBuffer buf = builder.dataBuffer();
        RequestUpdateModel dataBuf = RequestUpdateModel.getRootAsRequestUpdateModel(buf);
        int featureSize = dataBuf.featureMapLength();
        int maskIndex = 0;
        for (int i = 0; i < featureSize; i++) {
            FeatureMap featureMap = dataBuf.featureMap(i);
            String dataName = featureMap.weightFullname();
            if ((dataName.indexOf("moment") <0) && (dataName.indexOf("learning") < 0)) {
                int dataLen = featureMap.dataLength();
                System.out.println("[Encrypt] feature name: " + featureMap.weightFullname() + " feature size: " + dataLen);
                for (int j = 0; j < dataLen; j++) {
                    float data = featureMap.data(j);
                    float maskData = data + featureMask[maskIndex];
                    maskIndex += 1;
                    featureMap.mutateData(j, maskData);
                    if (maskIndex <= 10) {
                        System.out.print("[Encrypt] ");
                        System.out.print("the feature before mask: " + data);
                        System.out.print("  the first mask: " + featureMask[maskIndex-1]);
                        System.out.print("  the feature after mask: " + featureMap.data(j));
                        System.out.println();
                    }

                }
            }
        }
        System.out.println("[Encrypt] total feature size in updateModel:"+maskIndex);
    }

    public FLClientStatus pwUnmasking() {
        status = cipher.reconstructSecrets();   // round3
        System.out.println("[Encrypt] =============GetClientList+SendReconstructSecret: "+status+"=============");
        return status;
    }


    public int[] dpMaskModel(FlatBufferBuilder builder) {
        // need todo jxl
        int[] featuresMap = new int[0];
        return featuresMap;
    }

}
