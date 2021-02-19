package java.com.mindspore.emojigame.images;

import android.content.Context;
import android.graphics.Bitmap;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.Objects;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public class ImageHelperImpl implements ImageHelper {

    private static final String DRAW_PATH = "emojiGame";

    private final File mDrawFiles;

    public ImageHelperImpl(Context context) {
        mDrawFiles = new File(context.getFilesDir(), DRAW_PATH);
        mDrawFiles.mkdir();
    }

    @Override
    public File saveBitmapAsJpeg(Bitmap bitmap) {
        File imagePath = new File(mDrawFiles, String.format("%s.jpeg", System.currentTimeMillis()));

        try (FileOutputStream out = new FileOutputStream(imagePath)) {
            bitmap.compress(Bitmap.CompressFormat.JPEG, 100, out);
        } catch (IOException e) {
            e.printStackTrace();
        }

        return imagePath;
    }

    @Override
    public Future<File> saveBitmapAsJpegAsync(Bitmap bitmap) {
        ExecutorService executor = Executors.newSingleThreadExecutor();
        return executor.submit(new SaveBitmapCallable(bitmap, mDrawFiles));
    }

    @Override
    public void clearAllImages() {
        ExecutorService executor = Executors.newSingleThreadExecutor();
        executor.execute(new RemoveSavedFilesRunnable(mDrawFiles));
    }

    @Override
    public void deleteFile(File file) {
        ExecutorService executor = Executors.newSingleThreadExecutor();
        executor.execute(new RemoveFileRunnable(file));
    }

    static private class SaveBitmapCallable implements Callable<File> {

        private final File mDirectory;
        private final Bitmap mBitmap;

        SaveBitmapCallable(Bitmap bitmap, File file) {
            mBitmap = bitmap;
            mDirectory = file;
        }

        @Override
        public File call() {

            File imagePath = new File(mDirectory, String.format("%s.jpeg", System.currentTimeMillis()));

            try (FileOutputStream out = new FileOutputStream(imagePath)) {
                mBitmap.compress(Bitmap.CompressFormat.JPEG, 100, out);
            } catch (IOException e) {
                e.printStackTrace();
            }

            return imagePath;
        }

    }

    static private class RemoveSavedFilesRunnable implements Runnable {

        private final File mDirectory;

        RemoveSavedFilesRunnable(File file) {
            mDirectory = file;
        }

        @Override
        public void run() {
            delete(mDirectory);
        }

        private boolean delete(File directory) {

            if (directory.isDirectory()) {
                try {
                    for (File child : Objects.requireNonNull(directory.listFiles())) {
                        delete(child);
                    }
                } catch (Exception ignored) {
                }
            }

            return directory.delete();
        }

    }

    static private class RemoveFileRunnable implements Runnable {

        private final File mFile;

        RemoveFileRunnable(File file) {
            mFile = file;
        }

        @Override
        public void run() {
            mFile.delete();
        }

    }

}
