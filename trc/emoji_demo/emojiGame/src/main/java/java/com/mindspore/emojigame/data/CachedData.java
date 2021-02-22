package java.com.mindspore.emojigame.data;

import java.io.File;
import java.util.HashMap;
import java.util.Map;

public class CachedData {

    private static CachedData instance;

    public static CachedData getInstance() {
        if (instance == null) {
            instance = new CachedData();
        }
        return instance;
    }

    private int mEmojiQty = 3;
    private boolean mDebugMode = false;
    private Map<String, Integer> mTrainingFilesMap = new HashMap<>();

    public void setEmojiQuantity(int qty) {
        mEmojiQty = qty;
    }

    public int getEmojiQuantity() {
        return mEmojiQty;
    }

    public void setDebugMode(boolean mode) {
        mDebugMode = mode;
    }

    public boolean isDebugMode() {
        return mDebugMode;
    }

    public Map<String, Integer> getTrainingMap() {
        return mTrainingFilesMap;
    }

    public void addNewTrainingFile(File file, int label) {
        mTrainingFilesMap.put(file.getAbsolutePath(), label);
    }

    public void clearTrainingMap() {
        mTrainingFilesMap.clear();
    }

}
