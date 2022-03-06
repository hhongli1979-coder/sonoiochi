/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2022. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.mindspore.flclient.compression;

import java.util.List;

public class Pseudorandom {
    private int SEED = 2147483647;

    private static final int M = 2147483647;
    private static final double M1 = 4294967294.0;
    private static final int A = 48271;

    public void setSeed(int seed) {
        this.SEED = seed + M;
        random();
    }

    public int getSeed() {
        return this.SEED;
    }

    public double random() {
        SEED = (SEED * A) % M;
        return ((double) (SEED) / M1 + 0.5);
    }

    public void shuffle(List<Integer> feature_maps) {
        int size = feature_maps.size();
        for (int i = 0; i < size; ++i) {
            double rand = random();
            int j = (int) (rand * (size - i)) + i;
            int temp = feature_maps.get(i);
            feature_maps.set(i, feature_maps.get(j));
            feature_maps.set(j, temp);
        }
    }
}
