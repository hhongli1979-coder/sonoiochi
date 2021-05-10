package com.huawei.flclient.model;

import com.mindspore.lite.MSTensor;
import com.mindspore.lite.TrainSession;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

public class AdInferBert {
    private static AdInferBert adInferBert;

    private int batchSize;
    private int batchNum;
    private int dataSize;
    private TrainSession trainSession;
    private List<Feature> features;
    private ByteBuffer inputIdBufffer;
    private ByteBuffer tokenIdBufffer;
    private ByteBuffer maskIdBufffer;

    static {
        System.loadLibrary("mindspore-lite-jni");
    }

    public static synchronized AdInferBert getInstance() {
        if (adInferBert == null) {
            adInferBert = new AdInferBert();
        }
        return adInferBert;
    }

    private int initDataSet(String exampleFile, String vocabFile, String idsFile,int batchSize) {
        if(batchSize <= 0) {
            System.err.println("batch size need more than 0");
            return -1;
        }
        features = DataSet.init(exampleFile, vocabFile,idsFile,false);
        this.batchSize = batchSize;
        batchNum = features.size() / batchSize;
        return features.size();
    }
    private int initSessionAndInputs(String modelPath) {
        trainSession = SessionUtil.initSession(modelPath);
        if(trainSession == null) {
            return -1;
        }
        List<MSTensor> inputs = trainSession.getInputs();
        MSTensor tokenIdTensor = inputs.get(0);
        int inputLength = tokenIdTensor.elementsNum(); // labelId,tokenId,inputId,maskId has same size
        if(batchSize <= 0) {
            System.out.println("batch size need more than 0");
            return -1;
        }
        dataSize = inputLength / batchSize;
        inputIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        tokenIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        maskIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        inputIdBufffer.order(ByteOrder.nativeOrder());
        tokenIdBufffer.order(ByteOrder.nativeOrder());
        maskIdBufffer.order(ByteOrder.nativeOrder());
        return 0;
    }
    private List<Integer> fillAdInferBertInput(int batchIdx) {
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

    private float calculateAccracy( List<Integer> labels) {
        int numOfClass = 5;
        MSTensor outputTensor = SessionUtil.searchOutputsForSize(trainSession,batchSize* numOfClass);
        if(outputTensor == null) {
            return Float.NaN;
        }
        float[] scores = outputTensor.getFloatData();
        float accuracy = 0.0f;
        for(int b=0;b<batchSize;b++) {
            int maxIdx = 0;
            float maxScore = scores[numOfClass *b];
            for(int c = 0; c< numOfClass; c++) {
                if(scores[numOfClass *b+c] >maxScore) {
                    maxScore = scores[numOfClass *b+c];
                    maxIdx = c;
                }
            }
            if(labels.get(b) == maxIdx) {
                accuracy+=1;
            }
        }
        return accuracy/batchSize;
    }
    private float infer() {
        trainSession.eval();
        float totalAccuracy = 0.0f;
        for (int j = 0; j < batchNum; j++) {
            List<Integer> labels= fillAdInferBertInput(j);
            trainSession.runGraph();
            float curAcc = calculateAccracy(labels);
            if(Float.isNaN(curAcc)) {
                return Float.NaN;
            }
            totalAccuracy += curAcc;
            System.out.println("batch num:"+j+",acc is:"+curAcc);
        }
        System.out.println("total acc:"+totalAccuracy/batchNum);
        return totalAccuracy/batchNum;
    }

    public TrainSession getSession(){
        return trainSession;
    }

    public float inferModel(String modelPath,String dataFile,String vocabFile,String idsFile,int batchSize)  {
        System.out.println("==========Init dataFile,"+dataFile+ ",vocabFile,"+vocabFile+"=============");
        int inferSize = initDataSet(dataFile,vocabFile,idsFile,batchSize);
        if(inferSize == -1) {
            System.out.println("init dataset failed");
            return -1;
        }
        System.out.println("==========Train size,"+inferSize);
        System.out.println("==========Loading Model,"+modelPath+" Create Train Session=============");
        initSessionAndInputs(modelPath);
        System.out.println("==========Begin Infer Model=============");
        return infer();
    }

    public void free() {
        trainSession.free();
    }

    public static void main(String[] args) throws IOException {
        AdInferBert adInferBert = new AdInferBert();
        String dataFile = "/home/meng/zj10/mindspore/mindspore/lite/eval.txt";
        String vocabFile = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/vocab.txt";
        String idsFile = "/home/meng/zj10/fl/mindspore/mindspore/lite/vocab_map_ids.txt";
        String modelPath = "/home/meng/zj10/fl/mindspore/mindspore/lite/albert_ad_infer_new.mindir.ms";
        int batchSize =16;
        adInferBert.inferModel(modelPath,dataFile,vocabFile,idsFile,batchSize);
    }
}