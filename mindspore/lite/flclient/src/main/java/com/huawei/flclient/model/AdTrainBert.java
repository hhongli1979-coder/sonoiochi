package com.huawei.flclient.model;

import com.mindspore.lite.MSTensor;
import com.mindspore.lite.TrainSession;
import com.mindspore.lite.config.MSConfig;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class AdTrainBert {
    private int batchSize;
    private int batchNum;
    private int dataSize;
    private TrainSession trainSession;
    private List<Feature> features;
    private ByteBuffer inputIdBufffer;
    private ByteBuffer tokenIdBufffer;
    private ByteBuffer maskIdBufffer;
    private ByteBuffer labelIdBufffer;

    static {
        System.loadLibrary("mindspore-lite-jni");
    }
    public int initDataSet(String exampleFile, String vocabFile, int batchSize) throws IOException {
        features = DataSet.init(exampleFile, vocabFile,true);
        this.batchSize = batchSize;
        batchNum = features.size() / batchSize;
        return features.size();
    }
    public void initSessionAndInputs(String modelPath) {
        MSConfig msConfig = new MSConfig();
        // arg 0: DeviceType:DT_CPU -> 0
        // arg 1: ThreadNum -> 2
        // arg 2: cpuBindMode:NO_BIND ->  0
        // arg 3: enable_fp16 -> false
        msConfig.init(0, 1, 0, false);
        trainSession = new TrainSession();
        trainSession.init(modelPath, msConfig);
        trainSession.setLearningRate(0.01f);
        List<MSTensor> inputs = trainSession.getInputs();
        MSTensor labelIdTensor = inputs.get(0);
        int inputLength = labelIdTensor.elementsNum(); // labelId,tokenId,inputId,maskId has same size
        dataSize = inputLength / batchSize;
        inputIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        tokenIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        maskIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        labelIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        inputIdBufffer.order(ByteOrder.nativeOrder());
        tokenIdBufffer.order(ByteOrder.nativeOrder());
        maskIdBufffer.order(ByteOrder.nativeOrder());
        labelIdBufffer.order(ByteOrder.nativeOrder());
    }
    public void fillAdTrainBertInput(int batchIdx) throws IOException {
        inputIdBufffer.clear();
        tokenIdBufffer.clear();
        maskIdBufffer.clear();
        labelIdBufffer.clear();
        for (int i = 0; i < batchSize; i++) {
            Feature feature = features.get(batchIdx * batchSize + i);
            for (int j = 0; j < dataSize; j++) {
                inputIdBufffer.putInt(feature.inputIds[j]);
            }
            for (int j = 0; j < dataSize; j++) {
                tokenIdBufffer.putInt(feature.tokenIds[j]);
            }
            for (int j = 0; j < dataSize; j++) {
                maskIdBufffer.putInt(feature.inputMasks[j]);
            }
            for (int j = 0; j < dataSize; j++) {
                labelIdBufffer.putInt(feature.inputIds[j]);
            }
        }
        List<MSTensor> inputs = trainSession.getInputs();
        MSTensor labelIdTensor = inputs.get(0);
        MSTensor tokenIdTensor = inputs.get(1);
        MSTensor inputIdTensor = inputs.get(2);
        MSTensor maskIdTensor = inputs.get(3);
        labelIdTensor.setData(labelIdBufffer);
        tokenIdTensor.setData(tokenIdBufffer);
        inputIdTensor.setData(inputIdBufffer);
        maskIdTensor.setData(maskIdBufffer);
    }

    private MSTensor searchOutputsForSize(int size) {
        Map<String, MSTensor> outputs = trainSession.getOutputMapByTensor();
        for (MSTensor tensor : outputs.values()) {
            if (tensor.elementsNum() == size) {
                return tensor;
            }
        }
        System.err.println("can not find output the tensor which element num is " + size);
        return null;
    }

    public float getLoss() {
        MSTensor tensor = searchOutputsForSize(1);
        return tensor.getFloatData()[0];
    }

    public int trainLoop(int epoches) throws IOException {
        trainSession.train();
        for (int i = 0; i < epoches; i++) {
            float sumLossPerEpoch = 0.0f;
            for (int j = 0; j < batchNum; j++) {
                fillAdTrainBertInput(j);
                trainSession.runGraph();
                float loss = getLoss();
                sumLossPerEpoch += loss;
                System.out.println("------batch:"+j+",loss:"+loss+"-----------");
            }
            System.out.println("----------epoch:" + i + ",mean loss:" + sumLossPerEpoch / batchNum + "----------");
        }
        return 0;
    }
    public int trainModel(String modelPath,String dataFile,String vocabFile,int epoches,int batchSize) throws IOException {
        System.out.println("==========Init dataFile,"+dataFile+ ",vocabFile,"+vocabFile+"=============");
        initDataSet(dataFile,vocabFile,batchSize);
        System.out.println("==========Loading Model,"+modelPath+" Create Train Session=============");
        initSessionAndInputs(modelPath);
        System.out.println("==========Begin Train Model=============");
        getFeatures();
        updateFeatures(modelPath);
        System.out.println("-----after update features------");
        getFeatures();
        trainLoop(epoches);
        trainSession.free();
        return 0;
    }
    public int getFeatures() {
        List<MSTensor> featuresMap= trainSession.getFeaturesMap();
        for(int i=0;i<5;i++){
            MSTensor feature = featuresMap.get(i);
            float[] data= feature.getFloatData();
            String name = feature.tensorName();
            int elements = feature.elementsNum();
            System.out.println("tensorname:"+name+",len,"+elements+","+data[0]);
        }
        return 0;
    }
    public int updateFeatures(String modelName) {
        List<MSTensor> tensors = new ArrayList<>();
        String name = "albert.embedding_postprocessor.layernorm.gamma";
        ByteBuffer newData = ByteBuffer.allocateDirect( 128*Float.BYTES);
        newData.order(ByteOrder.nativeOrder());
        for (int j = 0; j <128; j++) {
            newData.putFloat(2.2f);
        }
        MSTensor ms = new MSTensor(name,newData);
        tensors.add(ms);
        trainSession.updateFeatures(modelName,tensors);
        return 0;
    }

    public static void main(String[] args) throws IOException {
        AdTrainBert adTrainBert = new AdTrainBert();
        String dataFile = "/home/meng/zj10/mindspore/mindspore/lite/102.txt";
        String vocabFile = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/vocab.txt";
        String modelPath = "/home/meng/zj10/mindspore/mindspore/lite/albert_ad_train.mindir.ms";
        int epoches = 1;
        int batchSize = 4;
        adTrainBert.trainModel(modelPath,dataFile,vocabFile,epoches,batchSize);

    }
}
