package java.com.mindspore.emojigame.images;

import android.graphics.Bitmap;

import java.io.File;
import java.util.concurrent.Future;

public interface ImageHelper {

    File saveBitmapAsJpeg(Bitmap bitmap);
    Future<File> saveBitmapAsJpegAsync(Bitmap bitmap);
    void clearAllImages();
    void deleteFile(File file);

}
