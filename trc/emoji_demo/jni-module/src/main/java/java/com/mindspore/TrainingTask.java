package java.com.mindspore;

import java.util.Map;

public class TrainingTask implements Runnable {

    private Map<String, Integer> mTrainingData;

    TrainingTask(Map<String, Integer> trainingData) {
        mTrainingData = trainingData;
    }

    @Override
    public void run() {
        MindSporeJNI.buildDataAndTrain(MindSporeApi.TRAINING_MODEL, mTrainingData);
    }
}
