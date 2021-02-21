package java.com.mindspore;

import android.content.Context;
import android.content.res.AssetManager;
import android.util.Pair;

import org.json.JSONArray;
import org.json.JSONObject;

import java.com.mindspore.jni.R;
import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public class MindSporeApi {

    private static final String LETTERS_MODEL = "letters_model";
    private static final String EMOJI_MODEL = "emoji_model";
    public static final String TRAINING_MODEL = "training_model";

    private static final String EMOJI_GAME_APP = "emojiGame";
    private static final String EMOJI_CLASSIFIER_PRETRAINED_MODEL = "EmojiClassifierPretrained.ms";
    private static final String EMOJI_CLASSIFIER_NEW_MODEL = "EmojiClassifierNew.ms";

    public static void initialize(Context context) {

        File dataFile = new File(context.getFilesDir(), "data");
        dataFile.mkdir();

        try {
//            1. copy all models to internalStorage/models
//            2. read the json from assets and init configure
            String jsonTxt = readJsonFile(context.getApplicationContext().getAssets(), "HdcTodConf.json");
            JSONObject rootObject = new JSONObject(jsonTxt);

            MindSporeJNI.configure(rootObject);
        } catch (Exception ignored) {}
    }

    public static String recognizeLetter(String filePath, Context context) {
        List<String> listFiles = new ArrayList<>();
        listFiles.add(filePath);

        try {
            int result = getResponseLabel(MindSporeJNI.eval(LETTERS_MODEL, listFiles), LETTERS_MODEL);

            if (Constants.lettersMap.containsKey(result)) {
                return Constants.lettersMap.get(result);
            } else {
                return context.getResources().getString(R.string.unknown);
            }

        } catch (Exception e) {
            return context.getResources().getString(R.string.unknown);
        }
    }

    public static int recognizeEmoji(String filePath) {
        List<String> listFiles = new ArrayList<>();
        listFiles.add(filePath);

        try {
            int result = getResponseLabel(MindSporeJNI.eval(EMOJI_MODEL, listFiles), EMOJI_MODEL);

            if (Constants.emojiMap.containsKey(result)) {
                return Constants.emojiMap.get(result);
            } else {
                return -1;
            }

        } catch (Exception e) {
            return -1;
        }
    }

    public static Future<?> train(Map<String, Integer> imagesPathMap, TrainingListener listener) {
        MindSporeJNI.setTrainingListener(listener);

        ExecutorService executor = Executors.newSingleThreadExecutor();
        return executor.submit(new TrainingTask(imagesPathMap));
    }

    public static void clearTrainingListener() {
        MindSporeJNI.clearTrainingListener();
    }

    private static JSONObject getJsonObjectOfModel(String appName, String appDataPath, String modelName, String modelPath) {
        try {
            JSONObject model = new JSONObject();
            model.put("AppName", appName);
            model.put("AppData", appDataPath);
            model.put("ModelName", modelName);
            model.put("MsModelPath", modelPath);
            model.put("BatchSize", 100);
            model.put("MaxEpochs", 100);
            model.put("CPU", 1);
            model.put("Thread", 1);

            return model;
        } catch (Exception ignored) { }

        return null;
    }

    private static int getResponseLabel(Map<String, List<Pair<Integer, Float>>> response, String modelName) {
        Pair<Integer, Float> maxConfidentPair = response.get(modelName).get(0);
        for (Pair<Integer, Float> pair : response.get(modelName)) {
            if (maxConfidentPair.second > pair.second)
                maxConfidentPair = pair;
        }

        return maxConfidentPair.first;

    }

    private static String readJsonFile(AssetManager assetManager, String filename) {
        String content  = "";

        BufferedReader reader = null;
        try {
            reader = new BufferedReader(
                    new InputStreamReader(assetManager.open(filename), "UTF-8"));

            String line;
            while ((line = reader.readLine()) != null) {
                content += line;
            }
        } catch (IOException e) {
           // Log.d(TAG, e.toString());
        } finally {
            if (reader != null) {
                try {
                    reader.close();
                } catch (IOException e) {
                    //Log.d(TAG, e.toString());
                }
            }
        }

        return content;
    }

}
