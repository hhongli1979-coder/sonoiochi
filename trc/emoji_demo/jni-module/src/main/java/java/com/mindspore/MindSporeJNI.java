package java.com.mindspore;

import android.util.Pair;

import androidx.annotation.Keep;

import org.json.JSONObject;

import java.util.List;
import java.util.Map;

public class MindSporeJNI {

    static {
        System.loadLibrary("mindspore-jni");
    }

    private static TrainingListener mTrainingListener;

    public static native void configure(JSONObject conf);


    public static native Map<String, List<Pair<Integer, Float>>> eval(String modelName, List<String> filePath);
    public static native void buildDataAndTrain(String modelName, Map<String, Integer> filePathMap);

    @Keep
    public static void step(String modelName, int epochNumber, float accuracy, float loss) {

        if (mTrainingListener != null)
            mTrainingListener.onTrainingStep(epochNumber, accuracy, loss);
    }

    public static void setTrainingListener(TrainingListener listener) {
        mTrainingListener = listener;
    }

    public static void clearTrainingListener() {
        mTrainingListener = null;
    }

}
