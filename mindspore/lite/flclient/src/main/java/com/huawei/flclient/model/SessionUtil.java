package com.huawei.flclient.model;

import com.mindspore.lite.MSTensor;
import com.mindspore.lite.TrainSession;
import com.mindspore.lite.config.MSConfig;
import mindspore.schema.FeatureMap;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class SessionUtil {
    public static Map<String,float[]> convertTensorTofeatures(List<MSTensor> tensors) {
        Map<String,float[]> features = new HashMap<>(tensors.size());
        for(MSTensor mstensor:tensors) {
            features.put(mstensor.tensorName(),mstensor.getFloatData());
        }
        return features;
    }
    public static List<MSTensor> getFeatures(TrainSession trainSession) {
        List<MSTensor> featuresMap= trainSession.getFeaturesMap();
        for(int i=0;i<5;i++){
            MSTensor feature = featuresMap.get(i);
            float[] data= feature.getFloatData();
            String name = feature.tensorName();
            int elements = feature.elementsNum();
            System.out.println("tensorname:"+name+",len,"+elements+","+data[0]);
        }
        return featuresMap;
    }
    public static int updateFeatures(TrainSession trainSession, String modelName, List<FeatureMap> featureMaps) {
        List<MSTensor> tensors = new ArrayList<>(featureMaps.size());
        for (FeatureMap newFeature:featureMaps) {
           ByteBuffer by = newFeature.dataAsByteBuffer();
           ByteBuffer newData = ByteBuffer.allocateDirect(by.remaining());
           newData.order(ByteOrder.nativeOrder());
           newData.put(by);
           tensors.add(new MSTensor(newFeature.weightFullname(),newData));
        }
        trainSession.updateFeatures(modelName,tensors);
        return 0;
    }

    public static TrainSession initSession(String modelPath) {
        MSConfig msConfig = new MSConfig();
        // arg 0: DeviceType:DT_CPU -> 0
        // arg 1: ThreadNum -> 2
        // arg 2: cpuBindMode:NO_BIND ->  0
        // arg 3: enable_fp16 -> false
        msConfig.init(0, 1, 0, false);
        TrainSession trainSession = new TrainSession();
        boolean status = trainSession.init(modelPath, msConfig);
        if(!status) {
            System.out.println("init session failed,"+modelPath);
            return null;
        }
        trainSession.setLearningRate(0.01f);
        return trainSession;
    }
    public static  MSTensor searchOutputsForSize(TrainSession trainSession,int size) {
        Map<String, MSTensor> outputs = trainSession.getOutputMapByTensor();
        for (MSTensor tensor : outputs.values()) {
            if (tensor.elementsNum() == size) {
                return tensor;
            }
        }
        System.err.println("can not find output the tensor which element num is " + size);
        return null;
    }
}
