package com.huawei.flclient;

public interface IFLJobResultCallback {
    /**
     *  Called at the end of an iteration for Fl job
     * @param modelName the name of model
     * @param iterationSeq Iteration number
     * @param resultCode Status Code
     */
    public void onFlJobIterationFinished(String modelName, int iterationSeq, int resultCode);

    /**
     * Called on completion for Fl job
     * @param modelName the name of model
     * @param iterationCount total Iteration numbers
     * @param resultCode Status Code
     */
    public void onFlJobFinished(String modelName, int iterationCount, int resultCode);
}
