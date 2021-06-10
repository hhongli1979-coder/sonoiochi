package com.huawei.flclient;

import java.util.logging.Logger;

public class FLJobResultCallback  implements IFLJobResultCallback{
    private static final Logger logger = Logger.getLogger(FLJobResultCallback.class.toString());
    public void onFlJobIterationFinished(String modelName, int iterationSeq, int resultCode) {
        logger.info(Common.addTag("[onFlJobIterationFinished] modelName: " + modelName + " iterationSeq: " + iterationSeq + " resultCode: " + resultCode));
    }
    public void onFlJobFinished(String modelName, int iterationCount, int resultCode) {
        logger.info(Common.addTag("[onFlJobFinished] modelName: " + modelName + " iterationCount: " + iterationCount + " resultCode: " + resultCode));
    }

}
