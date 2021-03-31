package com.huawei.flclient;
import com.google.flatbuffers.FlatBufferBuilder;
import mindspore.schema.FeatureMap;
import mindspore.schema.RequestUpdateModel;

import java.nio.ByteBuffer;
import java.security.SecureRandom;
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
    private double dp_eps;
    private double dp_delta;
    private double dp_norm_clip;
    private static double delta_error = 1e-6;  // should be larger than 1e-7
    private static Map<String, float[]> modelMap;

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

    public FLClientStatus setDPParameter(String fl_id, int iter, String ip, int port, boolean ifAsync, boolean use_elb, int serverNum, double diff_eps,
                                         double diff_delta, double diff_norm, Map<String, float[]> map) {
        try {
            this.fl_id = fl_id;
            this.iteration = iter;
            this.ip = ip;
            this.ifAsync = ifAsync;
            this.use_elb = use_elb;
            this.port = port;
            this.serverNum = serverNum;
            this.dp_eps = diff_eps;
            this.dp_delta = diff_delta;
            this.dp_norm_clip = diff_norm;
            this.modelMap = map;
            status = FLClientStatus.SUCCESS;
        } catch (Exception e) {
            e.printStackTrace();
            status = FLClientStatus.FAILED;
        }
        return status;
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


    private static float calculateErf(double x) {
        double result = 0;
        int segmentNum = 10000;
        double deltaX = x / segmentNum;
        // i = 0
        result += 1;
        // i = 1, 2, ..., segmentNum-1
        for (int i = 1; i < segmentNum; i++) {
            result += 2 * Math.exp(-Math.pow(deltaX * i, 2));
        }
        // i = segmentNum
        result += Math.exp(-Math.pow(deltaX * segmentNum, 2));
        return (float)(result * deltaX / Math.pow(Math.PI, 0.5));
    }

    private static double calculatePhi(double t) {
        return 0.5 * (1.0 + calculateErf((t / Math.sqrt(2.0))));
    }

    private static double calculateBPositive(double eps, double s) {
        return calculatePhi(Math.sqrt(eps * s)) - Math.exp(eps) * calculatePhi(-Math.sqrt(eps * (s + 2.0)));
    }

    private static double calculateBNegative(double eps, double s) {
        return calculatePhi(-Math.sqrt(eps * s)) - Math.exp(eps) * calculatePhi(-Math.sqrt(eps * (s + 2.0)));
    }

    private static double calculateSPositive(double eps, double targetDelta, double s_inf, double s_sup) {
        double delta_sup = calculateBPositive(eps, s_sup);
        while (delta_sup <= targetDelta) {
            s_inf = s_sup;
            s_sup = 2 * s_inf;
            delta_sup = calculateBPositive(eps, s_sup);
        }

        double s_mid = s_inf + (s_sup - s_inf) / 2.0;
        while (true) {
            double b = calculateBPositive(eps, s_mid);
            if (b <= targetDelta) {
                if (targetDelta - b <= delta_error) {
                    break;
                } else {
                    s_inf = s_mid;
                }
            } else {
                s_sup = s_mid;
            }
            s_mid = s_inf + (s_sup - s_inf) / 2.0;
        }
        return s_mid;
    }

    private static double calculateSNegative(double eps, double targetDelta, double s_inf, double s_sup) {
        double delta_sup = calculateBNegative(eps, s_sup);
        while (delta_sup > targetDelta) {
            s_inf = s_sup;
            s_sup = 2 * s_inf;
            delta_sup = calculateBNegative(eps, s_sup);
        }
        double s_mid = s_inf + (s_sup - s_inf) / 2.0;

        while (true) {
            double b = calculateBNegative(eps, s_mid);
            if (b <= targetDelta) {
                if (targetDelta - b <= delta_error) {
                    break;
                } else {
                    s_sup = s_mid;
                }
            } else {
                s_inf = s_mid;
            }
            s_mid = s_inf + (s_sup - s_inf) / 2.0;
        }
        return s_mid;
    }

    private static double calculateSigma(double clipNorm, double eps, double target_delta) {
        double deltaZero = calculateBPositive(eps, 0);
        double alpha = 1;
        if (target_delta > deltaZero) {
            double s = calculateSPositive(eps, target_delta, 0, 1);
            alpha = Math.sqrt(1.0 + s / 2.0) - Math.sqrt(s / 2.0);
        } else if (target_delta < deltaZero) {
            double s = calculateSNegative(eps, target_delta, 0, 1);
            alpha = Math.sqrt(1.0 + s / 2.0) + Math.sqrt(s / 2.0);
        }
        return alpha * clipNorm / Math.sqrt(2.0 * eps);
    }

    public int[] dpMaskModel(FlatBufferBuilder builder, String modelName) {
        // get feature map
        LiteTrain liteTrain = LiteTrain.getInstance();
        Map<String, float[]> map = liteTrain.getFeaturesMap(modelName);
        Iterator<String> iterator = map.keySet().iterator();


        Map<String, float[]> mapBeforeTrain = modelMap;
        // calculate sigma
        double gaussianSigma = calculateSigma(dp_norm_clip, dp_eps, dp_delta);
        System.out.println("----Sigma----:"+gaussianSigma);

        // prepare gaussian noise
        SecureRandom random = new SecureRandom();
        int randomInt = random.nextInt();
        Random r = new Random(randomInt);

        // calculate l2-norm of all layers' update array
        double updateL2Norm = 0;
        int layerNum = 0;
        while (iterator.hasNext()) {
            String key = iterator.next();
            if ((key.indexOf("Default") < 0) && (key.indexOf("nhwc") < 0) && (key.indexOf("moment") < 0) && (key.indexOf("learning") < 0))
            {
                layerNum +=1;
                float[] data = map.get(key);
                float[] dataBeforeTrain = mapBeforeTrain.get(key);
                for (int j = 0; j < data.length; j++) {
                    float rawData = data[j];
                    float rawDataBeforeTrain = dataBeforeTrain[j];
                    float updateData = rawData - rawDataBeforeTrain;
                    updateL2Norm += updateData * updateData;
                }
            }

        }
        updateL2Norm = Math.sqrt(updateL2Norm);
        double clip_factor = Math.min(1.0, dp_norm_clip/updateL2Norm);

        // clip and add noise
        int[] featuresMap = new int[layerNum];
        Iterator<String> iteratorNew = map.keySet().iterator();
        int i = 0;
        while (iteratorNew.hasNext()) {
            String key = iteratorNew.next();
            float[] data = map.get(key);
            if ((key.indexOf("Default") < 0) && (key.indexOf("nhwc") < 0) && (key.indexOf("moment") < 0) && (key.indexOf("learning") < 0))
            {
                float[] data2 = new float[data.length];
                float[] dataBeforeTrain = mapBeforeTrain.get(key);
                for (int j = 0; j < data.length; j++) {
                    float rawData = data[j];
                    float rawDataBeforeTrain = dataBeforeTrain[j];
                    float updateData = rawData - rawDataBeforeTrain;

                    // clip
                    updateData *= clip_factor;

                    // add noise
                    // simulate noise
                    double simNoise = 0;
                    for (int k = 0; k < 50; k++) {
                        double gaussianNoise = r.nextGaussian() * gaussianSigma;
                        simNoise += gaussianNoise;
                    }
                    double gaussianNoise = simNoise / 50.0;
//                double gaussianNoise = r.nextGaussian()*gaussianSigma;
                    updateData += gaussianNoise;
                    data2[j] = rawDataBeforeTrain + updateData;
                }
                int featureName = builder.createString(key);
                int weight = FeatureMap.createDataVector(builder, data2);
                int featureMap = FeatureMap.createFeatureMap(builder, featureName, weight);
                featuresMap[i] = featureMap;
                i += 1;
            }
        }

        return featuresMap;
    }

    public int[] microDPMaskModel(FlatBufferBuilder builder) {
        // need todo jxl
        // get feature map
        Train train = Train.getInstance();
        Map<String, float[]> map = train.deserializeFeatureMap();
        int featureSize = map.size();
        int[] featuresMap = new int[featureSize];
        Iterator<String> iterator = map.keySet().iterator();
        Map<String, float[]> mapBeforeTrain = modelMap;
        // calculate sigma
        double gaussianSigma = calculateSigma(dp_norm_clip, dp_eps, dp_delta);
        System.out.println("----Sigma----:"+gaussianSigma);

        // prepare gaussian noise
        SecureRandom random = new SecureRandom();
        int randomInt = random.nextInt();
        Random r = new Random(randomInt);

        // calculate l2-norm of all layers' update array
        double updateL2Norm = 0;
        while (iterator.hasNext()) {
            String key = iterator.next();
            float[] data = map.get(key);
            float[] dataBeforeTrain = mapBeforeTrain.get(key);
            for (int j = 0; j < data.length; j++) {
                float rawData = data[j];
                float rawDataBeforeTrain = dataBeforeTrain[j];
                float updateData = rawData - rawDataBeforeTrain;
                updateL2Norm += updateData*updateData;
            }
        }
        updateL2Norm = Math.sqrt(updateL2Norm);
        double clip_factor = Math.min(1.0, dp_norm_clip/updateL2Norm);

        // clip and add noise
        Iterator<String> iteratorNew = map.keySet().iterator();
        int i = 0;
        while (iteratorNew.hasNext()) {
            String key = iteratorNew.next();
            float[] data = map.get(key);
            float[] dataBeforeTrain = mapBeforeTrain.get(key);
            for (int j = 0; j < data.length; j++) {
                float rawData = data[j];
                float rawDataBeforeTrain = dataBeforeTrain[j];
                float updateData = rawData - rawDataBeforeTrain;

                // clip
                updateData *= clip_factor;

                // add noise
                double gaussianNoise = r.nextGaussian()*gaussianSigma;
                updateData += gaussianNoise;
                data[j] = rawDataBeforeTrain + updateData;
            }
            int featureName = builder.createString(key);
            int weight = FeatureMap.createDataVector(builder, data);
            int featureMap = FeatureMap.createFeatureMap(builder, featureName, weight);
            featuresMap[i] = featureMap;
            i += 1;
        }

        return featuresMap;
    }

}
