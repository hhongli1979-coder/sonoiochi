package com.huawei.flclient;

import com.huawei.flclient.model.AdInferBert;
import com.huawei.flclient.model.AdTrainBert;
import com.huawei.flclient.model.SessionUtil;
import com.huawei.flclient.model.TrainLenet;
import com.huawei.flclient.pki.PkiUtil;

import mindspore.schema.ResponseGetModel;
import org.checkerframework.checker.units.qual.C;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.logging.Logger;

import static com.huawei.flclient.FLParameter.SLEEP_TIME;

public class SyncFLJob {
    private static final Logger logger = Logger.getLogger(SyncFLJob.class.toString());
    private FLParameter flParameter = FLParameter.getInstance();
    private FLJobResultCallback flJobResultCallback = new FLJobResultCallback();

    public SyncFLJob() {
        initFlIDForPkiVerify();
    }

    private void initFlIDForPkiVerify() {
        if (flParameter.isPkiVerify()) {
            String equipCertHash = PkiUtil.genEquipCertHash(flParameter.getClientID());
            if (equipCertHash == null || equipCertHash.isEmpty()) {
                logger.severe(Common.addTag("equipCertHash is empty."));
                return;
            }
            logger.info(Common.addTag("flID for pki verify is: " + equipCertHash));
            flParameter.setFlID(equipCertHash);
        } else {
            flParameter.setFlID(flParameter.getClientID());
        }
    }

    public void flJobRun() {
        FLLiteClient client = new FLLiteClient();
        client.initSession();

        FLClientStatus curStatus;
        do {
            logger.info(Common.addTag("request flID: " + flParameter.getFlID()));
            logger.info(Common.addTag("flName: " + flParameter.getFlName()));
            int trainDataSize = client.setInput(flParameter.getTrainDataset());
            logger.info(Common.addTag("train path: " + flParameter.getTrainDataset()));
            logger.info(Common.addTag("train data size: " + trainDataSize));
            if (trainDataSize <= 0) {
                logger.severe(Common.addTag("unsolved error code in <client.setInput>: the return trainDataSize<=0"));
                curStatus = FLClientStatus.FAILED;
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                break;
            }
            client.setTrainDataSize(trainDataSize);

            // startFLJob
            {
                curStatus = client.startFLJob();
                while (curStatus == FLClientStatus.WAIT) {
                    waitSomeTime();
                    curStatus = client.startFLJob();
                }
                if (curStatus == FLClientStatus.RESTRAT) {
                    logger.info(Common.addTag("[startFLJob] out of time: need wait and request startFLJob again"));
                    if (flParameter.isTimer()) {
                        long waitTime = Common.getWaitTime(client.getNextRequestTime());
                        Common.sleep(waitTime);
                    } else{
                        waitSomeTime();
                    }
                    flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                    continue;
                } else if (curStatus == FLClientStatus.FAILED) {
                    logger.info(Common.addTag("[startFLJob] startFLJob failed"));
                    logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                    flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                    break;
                }
                logger.info(Common.addTag("[startFLJob] startFLJob succeed"));
                logger.info(Common.addTag("[startFLJob] curIteration: " + client.getIteration()));
            }

            // create mask
            curStatus = client.getFeatureMask();
            if (curStatus == FLClientStatus.RESTRAT) {
                waitSomeTime();
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                logger.info(Common.addTag("[Encrypt] create mask failed"));
                logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                break;
            }

            // train
            curStatus = client.localTrain();
            if (curStatus == FLClientStatus.FAILED) {
                logger.info(Common.addTag("[train] train failed"));
                logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                break;
            }
            logger.info(Common.addTag("[train] train succeed"));

            // updateModel
            curStatus = client.updateModel();
            while (curStatus == FLClientStatus.WAIT) {
                waitSomeTime();
                curStatus = client.updateModel();
            }
            if (curStatus == FLClientStatus.RESTRAT) {
                logger.info(Common.addTag("[updateModel] out of time: need wait and request startFLJob again"));
                if (flParameter.isTimer()) {
                    long waitTime = Common.getWaitTime(client.getNextRequestTime());
                    Common.sleep(waitTime);
                } else{
                    waitSomeTime();
                }
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                logger.info(Common.addTag("[updateModel] updateModel failed"));
                logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                break;
            }
            logger.info(Common.addTag("[updateModel] updateModel succeed"));

            // unmasking
            curStatus = client.unMasking();
            if (curStatus == FLClientStatus.RESTRAT) {
                waitSomeTime();
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                logger.info(Common.addTag("[Encrypt] unmasking failed"));
                logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                break;
            }


            // getModel
            curStatus = client.getModel();
            while (curStatus == FLClientStatus.WAIT) {
                waitSomeTime();
                curStatus = client.getModel();
            }
            if (curStatus == FLClientStatus.RESTRAT) {
                logger.info(Common.addTag("[getModel] out of time: need wait and request getModel again"));
                if (flParameter.isTimer()) {
                    long waitTime = Common.getWaitTime(client.getNextRequestTime());
                    Common.sleep(waitTime);
                } else{
                    waitSomeTime();
                }
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                continue;
            } else if (curStatus == FLClientStatus.FAILED) {
                logger.info(Common.addTag("[getModel] getModel failed"));
                logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                break;
            }
            logger.info(Common.addTag("[getModel] getModel succeed"));


            //test combine model from server
            if (flParameter.getTestDataset().equals("null")){
                logger.info(Common.addTag("[test] the testDataset is null, don't evaluate the combine model"));
            } else {
                curStatus = client.testCombineModel();
                if (curStatus == FLClientStatus.FAILED) {
                    logger.info(Common.addTag("[test] test failed"));
                    logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
                    flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
                    break;
                }
                logger.info(Common.addTag("[test] test succeed"));
            }
            logger.info(Common.addTag("========================================================the total response of " + client.getIteration() + ": " + curStatus + "======================================================================"));
            flJobResultCallback.onFlJobIterationFinished(flParameter.getFlName(), client.getIteration(), client.getRetcode());
        } while (client.getIteration() < client.getIterations());
        client.finalize();
        logger.info(Common.addTag("flJobRun finish"));
        flJobResultCallback.onFlJobFinished(flParameter.getFlName(), client.getIterations(), client.getRetcode());
    }





    public int[] modelInference(String flName, String dataPath, String vocabFile, String idsFile, String modelPath) {
        int[] labels = new int[0];
        try {
            if (flName.equals("adbert")) {
                AdInferBert adInferBert = AdInferBert.getInstance();
                logger.info(Common.addTag("===========model inference============="));
                labels = adInferBert.inferModel(modelPath, dataPath, vocabFile, idsFile);
                logger.info(Common.addTag("[model inference] the predicted labels: " + Arrays.toString(labels)));
                SessionUtil.free(adInferBert.getTrainSession());
                logger.info(Common.addTag("[model inference] inference finish"));
                return labels;
            } else if (flName.equals("lenet")) {
                TrainLenet trainLenet = TrainLenet.getInstance();
                logger.info(Common.addTag("===========model inference============="));
                labels = trainLenet.inferModel(modelPath, dataPath.split(",")[0]);
                logger.info(Common.addTag("[model inference] the predicted labels: " + Arrays.toString(labels)));
                SessionUtil.free(trainLenet.getTrainSession());
                logger.info(Common.addTag("[model inference] inference finish"));
            }
        } catch (Exception e) {
            e.printStackTrace();
            logger.severe(Common.addTag("[model inference] inference failed: catch Exception: " + e.getMessage()));
            throw new RuntimeException();
        }
        return labels;
    }

    public FLClientStatus getModel(boolean useElb, int serverNum, String ip, int port, String flName, String trainModelPath, String inferModelPath, boolean useSSL) {
        int tag = 0;
        FLParameter flParameter = FLParameter.getInstance();
        flParameter.setTrainModelPath(trainModelPath);
        flParameter.setInferModelPath(inferModelPath);
        FLClientStatus status = FLClientStatus.SUCCESS;
        try {
            if (flName.equals("adbert")) {
                List<String> classifierWeightName = new ArrayList<>();
                List<String> albertWeightName = new ArrayList<>();
                Common.setAlbertWeightName(albertWeightName);
                Common.setClassifierWeightName(classifierWeightName);
                flParameter.setAlbertWeightName(albertWeightName);
                flParameter.setClassifierWeightName(classifierWeightName);
                flParameter.setServerMod(ServerMod.HYBRID_TRAINING.toString());
                logger.info(Common.addTag("[getModel] ==========Loading train model, " + trainModelPath + " Create Train Session============="));
                AdTrainBert adTrainBert = AdTrainBert.getInstance();
                tag = adTrainBert.initSessionAndInputs(trainModelPath, true);
                logger.info(Common.addTag("[getModel] ==========Loading inference model, " + inferModelPath + " Create inference Session============="));
                AdInferBert adInferBert = AdInferBert.getInstance();
                tag = adInferBert.initSessionAndInputs(inferModelPath, false);
            } else if (flName.equals("lenet")) {
                flParameter.setServerMod(ServerMod.FEDERATED_LEARNING.toString());
                logger.info(Common.addTag("[getModel] ==========Loading train model, " + trainModelPath + " Create Train Session============="));
                TrainLenet trainLenet = TrainLenet.getInstance();
                tag = trainLenet.initSessionAndInputs(trainModelPath, true);
            }

            flParameter.setUseSSL(useSSL);
            FLCommunication flCommunication = FLCommunication.getInstance();
            String url = Common.generateUrl(useElb, ip, port, serverNum);
            logger.info(Common.addTag("[getModel] ===========getModel url: " + url + "=============="));
            GetModel getModelBuf = GetModel.getInstance();
            byte[] buffer = getModelBuf.getRequestGetModel(flName, 0);
            byte[] message = flCommunication.syncRequest(url + "/getModel", buffer);
            logger.info(Common.addTag("[getModel] get model request success"));
            ByteBuffer debugBuffer = ByteBuffer.wrap(message);
            ResponseGetModel responseDataBuf = ResponseGetModel.getRootAsResponseGetModel(debugBuffer);
            status = getModelBuf.doResponse(responseDataBuf);
            logger.info(Common.addTag("[getModel] success!"));
        }catch (Exception e) {
            e.printStackTrace();
            logger.severe(Common.addTag("[getModel] unsolved error code: catch IOException: " + e.getMessage()));
            status = FLClientStatus.FAILED;
        }
        if (flName.equals("adbert")) {
            logger.info(Common.addTag("===========free train session============="));
            AdTrainBert adTrainBert = AdTrainBert.getInstance();
            SessionUtil.free(adTrainBert.getTrainSession());
            logger.info(Common.addTag("===========free inference session============="));
            AdInferBert adInferBert = AdInferBert.getInstance();
            SessionUtil.free(adInferBert.getTrainSession());
        } else if (flName.equals("lenet")) {
            logger.info(Common.addTag("===========free session============="));
            TrainLenet trainLenet = TrainLenet.getInstance();
            SessionUtil.free(trainLenet.getTrainSession());
        }
        return status;
    }


    private void waitSomeTime() {
        if (flParameter.getSleepTime() != 0)
            Common.sleep(flParameter.getSleepTime());
        else
            Common.sleep(SLEEP_TIME);
    }

}
