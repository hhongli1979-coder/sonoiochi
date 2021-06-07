package com.huawei.flclient;

import java.util.ArrayList;
import java.util.List;
import java.util.logging.Logger;


public class FLParameter {
    private static final Logger logger = Logger.getLogger(FLParameter.class.toString());
    // for Adbert
    private List<String> classifierWeightName = new ArrayList<>();
    private List<String> albertWeightName = new ArrayList<>();

    public static final int TIME_OUT = 100;
    public static final int SLEEP_TIME = 1000;
    private String hostName;
    private String certPath;

    private String trainDataset;
    private String vocabFile = "null";
    private String idsFile = "null";
    private String testDataset = "null";
    private String flName;
    private String trainModelPath;
    private String inferModelPath;
    private String clientID;
    private String flID;
    private String ip;
    private int port;
    private boolean useSSL = false;
    private String encryptLevel = "NotEncrypt";
    private String earlyStopMod = "NotEarlyStop";
    private int timeOut;
    private int sleepTime;
    private boolean useElb = false;
    private int serverNum = 1;
    private long timestamp;


    private String serverMod = ServerMod.HYBRID_TRAINING.toString();
    private boolean timer = true;
    private int timeWindow = 6000;
    private int reRequestNum = timeWindow / SLEEP_TIME + 1;
    
    private String autoscalingTag =  "The cluster is in safemode.";
    private static FLParameter flParameter;

    private FLParameter() {
        // set classifierWeightName albertWeightName
        Common.setClassifierWeightName(classifierWeightName);
        Common.setAlbertWeightName(albertWeightName);

    }

    public static synchronized FLParameter getInstance() {
        if (flParameter == null) {
            flParameter = new FLParameter();
        }
        return flParameter;
    }

    public List<String> getClassifierWeightName() {
        if (classifierWeightName.isEmpty()){
            logger.severe(Common.addTag("[flParameter] the parameter of <classifierWeightName> is null, please set it before use"));
            throw new RuntimeException();
        }
        return classifierWeightName;
    }

    public void setClassifierWeightName(List<String> classifierWeightName) {
        this.classifierWeightName = classifierWeightName;
    }

    public List<String> getAlbertWeightName() {
        if (albertWeightName.isEmpty()){
            logger.severe(Common.addTag("[flParameter] the parameter of <classifierWeightName> is null, please set it before use"));
            throw new RuntimeException();
        }
        return albertWeightName;
    }

    public void setAlbertWeightName(List<String> albertWeightName) {
        this.albertWeightName = albertWeightName;
    }

    public String getHostName() {
        if (hostName.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <hostName> is null, please set it before use"));
            throw new RuntimeException();
        }
        return hostName;
    }

    public void setHostName(String hostName) {
        this.hostName = hostName;
    }

    public String getCertPath() {
        if (certPath.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <certPath> is null, please set it before use"));
            throw new RuntimeException();
        }
        return certPath;
    }

    public void setCertPath(String certPath) {
        this.certPath = certPath;
    }

    public String getTrainDataset() {
        if (trainDataset.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <trainDataset> is null, please set it before use"));
            throw new RuntimeException();
        }
        return trainDataset;
    }

    public void setTrainDataset(String trainDataset) {
        this.trainDataset = trainDataset;
    }

    public String getVocabFile() {
        return vocabFile;
    }

    public void setVocabFile(String vocabFile) {
        this.vocabFile = vocabFile;
    }

    public String getIdsFile() {
        return idsFile;
    }

    public void setIdsFile(String idsFile) {
        this.idsFile = idsFile;
    }

    public String getTestDataset() {
        return testDataset;
    }

    public void setTestDataset(String testDataset) {
        this.testDataset = testDataset;
    }

    public String getFlName() {
        if (flName.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <flName> is null, please set it before use"));
            throw new RuntimeException();
        }
        return flName;
    }

    public void setFlName(String flName) {
        this.flName = flName;
    }

    public String getTrainModelPath() {
        if (trainModelPath.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <modelPath> is null, please set it before use"));
            throw new RuntimeException();
        }
        return trainModelPath;
    }

    public void setTrainModelPath(String trainModelPath) {
        this.trainModelPath = trainModelPath;
    }

    public String getInferModelPath() {
        if (trainModelPath.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <modelPath> is null, please set it before use"));
            throw new RuntimeException();
        }
        return inferModelPath;
    }

    public void setInferModelPath(String inferModelPath) {
        this.inferModelPath = inferModelPath;
    }

    public String getFlID() {
        if (flID.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <flID> is null, please set it before use"));
            throw new RuntimeException();
        }
        return flID;
    }

    public void setFlID(String flID) {
        this.flID = flID;
    }

    public String getIp() {
        if (ip.equals("")){
            logger.severe(Common.addTag("[flParameter] the parameter of <ip> is null, please set it before use"));
            throw new RuntimeException();
        }
        return ip;
    }

    public void setIp(String ip) {
        this.ip = ip;
    }

    public boolean isUseSSL() {
        return useSSL;
    }

    public void setUseSSL(boolean useSSL) {
        this.useSSL = useSSL;
    }

    public int getPort() {
        if (port == 0){
            logger.severe(Common.addTag("[flParameter] the parameter of <port> is null, please set it before use"));
            throw new RuntimeException();
        }
        return port;
    }

    public void setPort(int port) {
        this.port = port;
    }

    public EncryptLevel getEncryptLevel() {
        return EncryptLevel.valueOf(encryptLevel);
    }

    public void setEncryptLevel(String encryptLevel) {
        this.encryptLevel = encryptLevel;
    }

    public EarlyStopMod getEarlyStopMod() {
        return EarlyStopMod.valueOf(earlyStopMod);
    }

    public void setEarlyStopMod(String earlyStopMod) {
        this.earlyStopMod = earlyStopMod;
    }

    public int getTimeOut() {
        return timeOut;
    }

    public void setTimeOut(int timeOut) {
        this.timeOut = timeOut;
    }

    public int getSleepTime() {
        return sleepTime;
    }

    public void setSleepTime(int sleepTime) {
        this.sleepTime = sleepTime;
    }

    public boolean isUseElb() {
        return useElb;
    }

    public void setUseElb(boolean useElb) {
        this.useElb = useElb;
    }

    public int getServerNum() {
        if (serverNum == 0){
            logger.severe(Common.addTag("[flParameter] the parameter of <serverNum> is null, please set it before use"));
            throw new RuntimeException();
        }
        return serverNum;
    }

    public void setServerNum(int serverNum) {
        this.serverNum = serverNum;
    }

    public long getTimestamp() {
        return timestamp;
    }

    public void setTimestamp(long timestamp) {
        this.timestamp = timestamp;
    }

    public String getServerMod() {
        return serverMod;
    }

    public void setServerMod(String serverMod) {
        this.serverMod = serverMod;
    }

    public boolean isTimer() {
        return timer;
    }

    public void setTimer(boolean timer) {
        this.timer = timer;
    }

    public int getTimeWindow() {
        return timeWindow;
    }

    public void setTimeWindow(int timeWindow) {
        this.timeWindow = timeWindow;
    }

    public int getReRequestNum() {
        return reRequestNum;
    }

    public void setReRequestNum(int reRequestNum) {
        this.reRequestNum = reRequestNum;
    }
    
    public String getClientID() {
        return clientID;
    }

    public void setClientID(String clientID) {
        this.clientID = clientID;
    }
    
    public String getAutoscalingTag() {
        return autoscalingTag;
    }

    public void setAutoscalingTag(String autoscalingTag) {
        this.autoscalingTag = autoscalingTag;
    }
}
