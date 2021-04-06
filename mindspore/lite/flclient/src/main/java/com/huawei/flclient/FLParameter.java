package com.huawei.flclient;

public class FLParameter {
    public static final int TIME_OUT = 100;
    public static final int SLEEP_TIME = 300;
    private String trainDataset;
    private int trainBatchNum;
    private String testDataset;
    private int testBatchNum;
    private int trainDataSize;
    private String flName;
    private String modelPath;
    private String flID;
    private String ip;
    private int port;
    private String encryptLevel = "NotEncrypt";
    private int timeOut;
    private int sleepTime;
    private boolean useElb = false;
    private int serverNum;

    private static FLParameter flParameter;

    private FLParameter() {
    }

    public static synchronized FLParameter getInstance() {
        if (flParameter == null) {
            flParameter = new FLParameter();
        }
        return flParameter;
    }

    public String getTrainDataset() {
        if (trainDataset.equals("")){
            System.out.println("[flParameter] the parameter of <trainDataset> is null, please set it before use");
            throw new RuntimeException();
        }
        return trainDataset;
    }

    public void setTrainDataset(String trainDataset) {
        this.trainDataset = trainDataset;
    }

    public int getTrainBatchNum() {
        if (trainBatchNum == 0){
            System.out.println("[flParameter] the parameter of <trainBatchNum> is null, please set it before use");
            throw new RuntimeException();
        }
        return trainBatchNum;
    }

    public void setTrainBatchNum(int trainBatchNum) {
        this.trainBatchNum = trainBatchNum;
    }

    public String getTestDataset() {
        return testDataset;
    }

    public void setTestDataset(String testDataset) {
        this.testDataset = testDataset;
    }

    public int getTestBatchNum() {
        return testBatchNum;
    }

    public void setTestBatchNum(int testBatchNum) {
        this.testBatchNum = testBatchNum;
    }

    public int getTrainDataSize() {
        if (trainDataSize == 0){
            System.out.println("[flParameter] the parameter of <trainDataSize> is null, please set it before use");
            throw new RuntimeException();
        }
        return trainDataSize;
    }

    public void setTrainDataSize(int trainDataSize) {
        this.trainDataSize = trainDataSize;
    }

    public String getFlName() {
        if (flName.equals("")){
            System.out.println("[flParameter] the parameter of <flName> is null, please set it before use");
            throw new RuntimeException();
        }
        return flName;
    }

    public void setFlName(String flName) {
        this.flName = flName;
    }

    public String getModelPath() {
        if (modelPath.equals("")){
            System.out.println("[flParameter] the parameter of <modelPath> is null, please set it before use");
            throw new RuntimeException();
        }
        return modelPath;
    }

    public void setModelPath(String modelPath) {
        this.modelPath = modelPath;
    }

    public String getFlID() {
        if (flID.equals("")){
            System.out.println("[flParameter] the parameter of <flID> is null, please set it before use");
            throw new RuntimeException();
        }
        return flID;
    }

    public void setFlID(String flID) {
        this.flID = flID;
    }

    public String getIp() {
        if (ip.equals("")){
            System.out.println("[flParameter] the parameter of <ip> is null, please set it before use");
            throw new RuntimeException();
        }
        return ip;
    }

    public void setIp(String ip) {
        this.ip = ip;
    }

    public int getPort() {
        if (port == 0){
            System.out.println("[flParameter] the parameter of <port> is null, please set it before use");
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
            System.out.println("[flParameter] the parameter of <serverNum> is null, please set it before use");
            throw new RuntimeException();
        }
        return serverNum;
    }

    public void setServerNum(int serverNum) {
        this.serverNum = serverNum;
    }
}
