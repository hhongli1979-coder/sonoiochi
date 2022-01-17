/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2021. All rights reserved.
 */

package com.mindspore.flclient.compress;

import java.util.List;

/**
 * Compress Weight Bean
 *
 * @since 2021-12-21
 */
public class CompressWeight {
    private String weightName;
    private List<Byte> compressData;
    private float minVal;
    private float maxVal;

    public CompressWeight() {
    }

    public CompressWeight(String weightName, List<Byte> compressData, float minVal, float maxVal) {
        this.weightName = weightName;
        this.compressData = compressData;
        this.minVal = minVal;
        this.maxVal = maxVal;
    }

    public String getWeightName() {
        return weightName;
    }

    public void setWeightName(String weightName) {
        this.weightName = weightName;
    }

    public List<Byte> getCompressData() {
        return compressData;
    }

    public void setCompressData(List<Byte> compressData) {
        this.compressData = compressData;
    }

    public float getMinVal() {
        return minVal;
    }

    public void setMinVal(float minVal) {
        this.minVal = minVal;
    }

    public float getMaxVal() {
        return maxVal;
    }

    public void setMaxVal(float maxVal) {
        this.maxVal = maxVal;
    }

    @Override
    public String toString() {
        return "CompressWeight{" +
                "weightName='" + weightName + '\'' +
                ", compressData=" + compressData +
                ", minVal=" + minVal +
                ", maxVal=" + maxVal +
                '}';
    }
}
