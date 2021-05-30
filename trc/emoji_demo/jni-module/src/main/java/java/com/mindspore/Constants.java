package java.com.mindspore;

import java.com.mindspore.jni.R;
import java.util.HashMap;
import java.util.Map;

public class Constants {

    private static final int ASCII_A_INDEX = 65;
    private static final int ASCII_Z_INDEX = 90;

    public static final Map<Integer, String> lettersMap = new HashMap<>();
    public static final Map<Integer, Integer> emojiMap = new HashMap<>();

    static {
        for (int i = ASCII_A_INDEX; i <= ASCII_Z_INDEX; i++) {
            lettersMap.put(i-ASCII_A_INDEX, Character.toString ((char) i));
        }

        lettersMap.put(ASCII_Z_INDEX-ASCII_A_INDEX+1, "Unknown");

        emojiMap.put(0, R.drawable.ic_emoji1);
        emojiMap.put(1, R.drawable.ic_emoji2);
        emojiMap.put(2, R.drawable.ic_emoji3);
        emojiMap.put(3, R.drawable.ic_emoji4);
        emojiMap.put(4, R.drawable.ic_emoji5);
        emojiMap.put(5, R.drawable.ic_emoji6);
        emojiMap.put(6, R.drawable.ic_emoji7);
        emojiMap.put(7, R.drawable.ic_emoji8);
        emojiMap.put(8, R.drawable.ic_emoji9);
    }

}
