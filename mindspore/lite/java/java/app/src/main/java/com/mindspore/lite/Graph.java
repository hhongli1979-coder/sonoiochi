/*
 * Copyright 2021 Huawei Technologies Co., Ltd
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

package com.mindspore.lite;

public class Graph {
    static {
        System.loadLibrary("mindspore-lite-jni");
    }
    private long GraphPtr = 0;

    /**
     * Construct function.
     */
    public Graph(){
        this.GraphPtr = 0;
    }

    /**
     * load ms file.
     *
     * @param file ms file.
     * @return load status.
     */
    public boolean Load(String file) {
      this.GraphPtr = load(file);
      return this.GraphPtr != 0L;
    }

    /**
     * Get graph pointer.
     *
     * @return graph pointer.
     */
    public long getGraphPtr() {
        return this.GraphPtr;
    }

    /**
     * Free graph.
     *
     * @return free status.
     */
    public boolean free() {return this.free(GraphPtr);}

    private native long load(String file);

    private native boolean free(long graphPtr);
}

