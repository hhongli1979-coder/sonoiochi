package java.com.mindspore;

public interface TrainingListener {

    void onTrainingStep(int epoch, float accuracy, float loss);

}
