package com.huawei.flclient;


import com.google.flatbuffers.FlatBufferBuilder;
import mindspore.schema.FeatureMap;
import mindspore.schema.FeatureMapList;
import mindspore.schema.RequestUpdateModel;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.Map;
import java.util.TreeMap;

public class LiteTrain {
    private static LiteTrain train;
    private long sessionPtr;

    private LiteTrain() {
    }

    public static synchronized LiteTrain getInstance() {
        if (train == null) {
            train = new LiteTrain();
        }
        return train;
    }

    // todo add msconfig
    public int init(String modelPath) {
         sessionPtr = NativeTrain.createSession(modelPath,0L);
         return 0;
    }

    public int initFromBuffer(ByteBuffer modelBuffer,int numThreads) {
        sessionPtr = NativeTrain.createSessionFromBuffer(modelBuffer,numThreads);
        return 0;
   }

    public int setInput(String fileSet) {
        return NativeTrain.setInput(fileSet);
    }

    public int  setAlbertInput(String trainFile,String[] vocabArray) {
        return NativeTrain.setBertInputFromArr(trainFile,vocabArray);
    }

    public int train(int batchSize,int epoches, int earlyStopMod) {
        return NativeTrain.train(sessionPtr, batchSize,epoches, earlyStopMod);
    }

    public int trainAlbert(int batchSize, int epoches, int earlyStopMod) {
        return NativeTrain.trainFromBuffer(sessionPtr, batchSize, epoches, earlyStopMod);
    }

    public float infer() {
        return NativeTrain.infer(sessionPtr);
    }

    public int[] getInferLabels() {
        return NativeTrain.getInferLabels(sessionPtr);
    }

    public int getInferLabel(String input_str,String vocab_file) {
        return NativeTrain.getInferLabel(sessionPtr, input_str, vocab_file);
    }

    public int getInferLabelFromVocab(String input_str,String[] vocab_arr, int topK) {
        return NativeTrain.getInferLabelFromVocab(sessionPtr, input_str, vocab_arr, topK);
    }

    public Map<String, float[]> getFeaturesMap() {
        return NativeTrain.getFeaturesMap(sessionPtr);
    }

    public int[] getSeralizeFeaturesMap(FlatBufferBuilder builder) {
        return NativeTrain.getSeralizeFeaturesMap(sessionPtr, builder);
    }

    public int updateFeatures(ArrayList<FeatureMap> featureMaps) {
        return NativeTrain.updateFeatures(sessionPtr, featureMaps);
    }

    public int free() {
        return NativeTrain.free(sessionPtr);
    }

}
