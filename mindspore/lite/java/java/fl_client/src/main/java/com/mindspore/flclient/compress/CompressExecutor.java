/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2021. All rights reserved.
 */

package com.mindspore.flclient.compress;

import com.google.flatbuffers.FlatBufferBuilder;

import com.mindspore.flclient.Common;
import com.mindspore.flclient.StartFLJob;
import mindspore.schema.CompressFeatureMap;
import mindspore.schema.FeatureMap;
import mindspore.schema.CompressType;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Logger;

import static mindspore.schema.CompressType.QUANT_MIN_MAX_8;
/**
 * Compress Executor
 *
 * @since 2021-12-21
 */
public class CompressExecutor {
    private static final Logger LOGGER = Logger.getLogger(CompressExecutor.class.toString());

    private static volatile CompressExecutor compressExecutor;

    private CompressExecutor() {}

    public static CompressExecutor getInstance() {
        if (compressExecutor == null) {
            synchronized (CompressExecutor.class) {
                if (compressExecutor == null) {
                    compressExecutor = new CompressExecutor();
                }
            }
        }
        return compressExecutor;
    }

    public List<FeatureMap> deCompressWeight(byte compressType, List<CompressFeatureMap> compressFeatureMapList) {
        if (!CompressMode.COMPRESS_TYPE_MAP.containsKey(compressType)) {
            return new ArrayList<>();
        }
        LOGGER.info(Common.addTag("[deCompressWeight] create " + CompressType.name(compressType) + " feature map."));
        int num_bits = CompressMode.COMPRESS_TYPE_MAP.get(compressType);
        if (compressType == QUANT_MIN_MAX_8) {
            return deCompressQuantMinMax(compressFeatureMapList, num_bits);
        }
        return new ArrayList<>();
    }

    private List<FeatureMap> deCompressQuantMinMax(List<CompressFeatureMap> compressFeatureMapList, int num_bits) {
        float temp1 = (float) (Math.pow(2, num_bits) - 1);
        float temp2 = (float) Math.pow(2, num_bits - 1);

        Map<String, float[]> deCompressFeatureMaps = new HashMap<>();
        int compressFeatureMapLength = compressFeatureMapList.size();
        for (int i = 0; i < compressFeatureMapLength; i++) {
            CompressFeatureMap compressFeatureMap = compressFeatureMapList.get(i);
            String weightName = compressFeatureMap.weightName();
            int compressDataLength = compressFeatureMap.compressDataLength();
            List<Byte> compressWeightList = new ArrayList<>();
            for (int j = 0; j < compressDataLength; j++) {
                compressWeightList.add(compressFeatureMap.compressData(j));
            }
            float minVal = compressFeatureMap.minVal();
            float maxVal = compressFeatureMap.maxVal();
            float scale_value = (float) ((maxVal - minVal) / temp1 + 1e-10);
            float[] params = new float[compressWeightList.size()];
            for (int j = 0; j < params.length; j++) {
                float val = (compressWeightList.get(j).intValue() + temp2) * scale_value + minVal;
                params[j] = val;
            }
            deCompressFeatureMaps.put(weightName, params);
        }

        List<FeatureMap> featureMaps = new ArrayList<>();
        for (String weightName : deCompressFeatureMaps.keySet()) {
            FlatBufferBuilder builder = new FlatBufferBuilder(0);
            int weightFullnameOffset = builder.createString(weightName);
            float[] data = deCompressFeatureMaps.get(weightName);
            int dataOffset = FeatureMap.createDataVector(builder, data);

            FeatureMap.startFeatureMap(builder);
            FeatureMap.addWeightFullname(builder, weightFullnameOffset);
            FeatureMap.addData(builder, dataOffset);

            int orc = FeatureMap.endFeatureMap(builder);
            builder.finish(orc);
            ByteBuffer buf = builder.dataBuffer();
            FeatureMap featureMap = FeatureMap.getRootAsFeatureMap(buf);

            featureMaps.add(featureMap);
        }
        return featureMaps;
    }
}