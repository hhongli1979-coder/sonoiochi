
import com.mindspore.lite.MSTensor;
import com.mindspore.lite.TrainSession;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

public class AdTrainBert {

    private static AdTrainBert adTrainBert;

    private int batchSize;
    private int batchNum;
    private int dataSize;
    private TrainSession trainSession;
    private List<Feature> features;
    private ByteBuffer inputIdBufffer;
    private ByteBuffer tokenIdBufffer;
    private ByteBuffer maskIdBufffer;
    private ByteBuffer labelIdBufffer;

    static {
        System.loadLibrary("mindspore-lite-jni");
    }
    public static synchronized AdTrainBert getInstance() {
        if (adTrainBert == null) {
            adTrainBert = new AdTrainBert();
        }
        return adTrainBert;
    }

    private int initSessionAndInputs(String modelPath) {
        trainSession = SessionUtil.initSession(modelPath);
        if(trainSession == null) {
            return -1;
        }
        List<MSTensor> inputs = trainSession.getInputs();
        MSTensor labelIdTensor = inputs.get(0);
        int inputLength = labelIdTensor.elementsNum(); // labelId,tokenId,inputId,maskId has same size
        if(batchSize <= 0) {
            System.out.println("batch size need more than 0");
            return -1;
        }
        dataSize = inputLength / batchSize;
        inputIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        tokenIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        maskIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        labelIdBufffer = ByteBuffer.allocateDirect(inputLength * Integer.BYTES);
        inputIdBufffer.order(ByteOrder.nativeOrder());
        tokenIdBufffer.order(ByteOrder.nativeOrder());
        maskIdBufffer.order(ByteOrder.nativeOrder());
        labelIdBufffer.order(ByteOrder.nativeOrder());
        return 0;
    }
    private void fillAdTrainBertInput(int batchIdx) {
        inputIdBufffer.clear();
        tokenIdBufffer.clear();
        maskIdBufffer.clear();
        labelIdBufffer.clear();
        for (int i = 0; i < batchSize; i++) {
            Feature feature = features.get(batchIdx * batchSize + i);
            for (int j = 0; j < dataSize; j++) {
                inputIdBufffer.putInt(feature.inputIds[j]);
            }
            for (int j = 0; j < dataSize; j++) {
                tokenIdBufffer.putInt(feature.tokenIds[j]);
            }
            for (int j = 0; j < dataSize; j++) {
                maskIdBufffer.putInt(feature.inputMasks[j]);
            }
            for (int j = 0; j < dataSize; j++) {
                labelIdBufffer.putInt(feature.inputIds[j]);
            }
        }
        List<MSTensor> inputs = trainSession.getInputs();
        MSTensor labelIdTensor = inputs.get(0);
        MSTensor tokenIdTensor = inputs.get(1);
        MSTensor inputIdTensor = inputs.get(2);
        MSTensor maskIdTensor = inputs.get(3);
        labelIdTensor.setData(labelIdBufffer);
        tokenIdTensor.setData(tokenIdBufffer);
        inputIdTensor.setData(inputIdBufffer);
        maskIdTensor.setData(maskIdBufffer);
    }

    private float getLoss() {
        MSTensor tensor = SessionUtil.searchOutputsForSize(trainSession,1);
        if(tensor == null) {
            System.err.println("cannot find loss tensor");
            return Float.NaN;
        }
        return tensor.getFloatData()[0];
    }
    private int trainLoop(int epoches) {
        trainSession.train();
        long startTime=System.currentTimeMillis();
        for (int i = 0; i < epoches; i++) {
            float sumLossPerEpoch = 0.0f;
            for (int j = 0; j < batchNum; j++) {
                fillAdTrainBertInput(j);
                trainSession.runGraph();
                float loss = getLoss();
                if(Float.isNaN(loss)) {
                    System.out.println("loss is nan");
                    return -1;
                }
                sumLossPerEpoch += loss;
                System.out.println("------batch:"+j+",loss:"+loss+"-----------");
            }
            System.out.println("----------epoch:" + i + ",mean loss:" + sumLossPerEpoch / batchNum + "----------");
            long endTime=System.currentTimeMillis();
            System.out.println("total train time "+(endTime-startTime)+"ms");
        }
        return 0;
    }
    public TrainSession getSession(){
        return trainSession;
    }

    public int initDataSet(String dataFile, String vocabFile,String idsFile, int batchSize) {
        System.out.println("==========Init dataFile,"+dataFile+ ",vocabFile,"+vocabFile+"=============");
        if(batchSize <= 0) {
            System.out.println("batch size need more than 0");
            return -1;
        }
        features = DataSet.init(dataFile, vocabFile,idsFile,true);
        this.batchSize = batchSize;
        batchNum = features.size() / batchSize;
        return features.size();
    }

    public int trainModel(String modelPath,int epoches) {
        System.out.println("==========Loading Model,"+modelPath+" Create Train Session=============");
        int status = initSessionAndInputs(modelPath);
        if(status== -1) {
            System.out.println("init session and inputs failed");
            return -1;
        }
        System.out.println("==========Begin Train Model=============");
        status = trainLoop(epoches);
        if(status== -1) {
            System.out.println("train loop failed");
            return -1;
        }
        if (epoches > 0) {
            trainSession.saveToFile(modelPath);
        }

        return 0;
    }
    public void free() {
        trainSession.free();
    }

    public static void main(String[] args) throws IOException {
        AdTrainBert adTrainBert = new AdTrainBert();
        String dataFile = "/home/meng/zj10/mindspore/mindspore/lite/101.txt";
        String vocabFile = "/home/meng/zj10/fl/mindspore/mindspore/lite/flclient/src/main/native/dataset/vocab.txt";
        String idsFile = "/home/meng/zj10/fl/mindspore/mindspore/lite/vocab_map_ids.txt";
        String modelPath = "/home/meng/zj10/fl/mindspore/mindspore/lite/albert_ad_train_new.mindir.ms";
        int epoches = 1;
        int batchSize = 16;
        adTrainBert.initDataSet(dataFile,vocabFile,idsFile,batchSize);
        adTrainBert.trainModel(modelPath,epoches);
    }
}