package com.huawei.flclient.model;

import com.mindspore.lite.MSTensor;
import com.mindspore.lite.TrainSession;
import com.mindspore.lite.config.MSConfig;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class AdInferBert {
    private int batchSize;
    private int batchNum;
    private int dataSize;
    private int numOfClass =  5;
    private TrainSession trainSession;
    private List<Feature> features;
    private ByteBuffer inputIdBufffer;
    private ByteBuffer tokenIdBufffer;
    private ByteBuffer maskIdBufffer;

    static {
        System.loadLibrary("mindspore-lite-jni");
    }
    public int initDataSet(String exampleFile, String vocabFile, int batchSize) throws IOException {
        features = DataSet.init(exampleFile, vocabFile,false);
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
        MSTensor tokenIdTensor = inputs.get(0);
        MSTensor inputIdTensor = inputs.get(1);
        MSTensor maskIdTensor = inputs.get(2);
        int inputLength = tokenIdTensor.elementsNum(); // labelId,tokenId,inputId,maskId has same size
        dataSize = inputLength / batchSize;
        inputIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        tokenIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        maskIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        inputIdBufffer.order(ByteOrder.nativeOrder());
        tokenIdBufffer.order(ByteOrder.nativeOrder());
        maskIdBufffer.order(ByteOrder.nativeOrder());
        tokenIdTensor.setData(tokenIdBufffer);
        inputIdTensor.setData(inputIdBufffer);
        maskIdTensor.setData(maskIdBufffer);
    }
    public List<Integer> fillAdInferBertInput(int batchIdx) throws IOException {
        inputIdBufffer.clear();
        tokenIdBufffer.clear();
        maskIdBufffer.clear();
        List<Integer> labels = new ArrayList<>(batchSize);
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
            labels.add(feature.labelIds);
        }
        List<MSTensor> inputs = trainSession.getInputs();

        MSTensor tokenIdTensor = inputs.get(0);
        MSTensor inputIdTensor = inputs.get(1);
        MSTensor maskIdTensor = inputs.get(2);
        tokenIdTensor.setData(tokenIdBufffer);
        inputIdTensor.setData(inputIdBufffer);
        maskIdTensor.setData(maskIdBufffer);
        return labels;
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
    public float calculateAccracy( List<Integer> labels) {
        MSTensor outputTensor = searchOutputsForSize(batchSize*numOfClass);
        float[] scores = outputTensor.getFloatData();
        float accuracy = 0.0f;
        for(int b=0;b<batchSize;b++) {
            int maxIdx = 0;
            float maxScore = scores[numOfClass*b];
            for(int c = 0;c<numOfClass;c++) {
                if(scores[numOfClass*b+c] >maxScore) {
                    maxScore = scores[numOfClass*b+c];
                    maxIdx = c;
                }
            }
            if(labels.get(b) == maxIdx) {
                accuracy+=1;
            }
        }
        return accuracy/batchSize;
    }
    public float infer() throws IOException {
        trainSession.eval();
        float totalAccuracy = 0.0f;
        for (int j = 0; j < batchNum; j++) {
                List<Integer> labels= fillAdInferBertInput(j);
                trainSession.runGraph();
                float curAcc = calculateAccracy(labels);
                totalAccuracy += curAcc;
            System.out.println("batch num:"+j+",acc is:"+curAcc);
        }
        System.out.println("total acc:"+totalAccuracy/batchNum);
        return totalAccuracy/batchNum;
    }

    public float inferModel(String modelPath,String dataFile,String vocabFile,int batchSize) throws IOException {
        System.out.println("==========Init dataFile,"+dataFile+ ",vocabFile,"+vocabFile+"=============");
        initDataSet(dataFile,vocabFile,batchSize);
        System.out.println("==========Loading Model,"+modelPath+" Create Train Session=============");
        initSessionAndInputs(modelPath);
        System.out.println("==========Begin Infer Model=============");
        float  acc = infer();
        trainSession.free();
        return acc;
    }

    public static void main(String[] args) throws IOException {
        AdInferBert adInferBert = new AdInferBert();
        String dataFile = "/home/meng/zj10/mindspore/mindspore/lite/eval.txt";
        String vocabFile = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/vocab.txt";
        String modelPath = "/home/meng/zj10/mindspore/mindspore/lite/albert_ad_infer.mindir.ms";
        int batchSize =16;
        adInferBert.inferModel(modelPath,dataFile,vocabFile,batchSize);
    }
}
