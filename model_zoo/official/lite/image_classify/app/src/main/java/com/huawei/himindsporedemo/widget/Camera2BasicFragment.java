/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2016-2020. All rights reserved.
 */

package com.huawei.himindsporedemo.widget;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.app.Dialog;
import android.content.Context;
import android.content.DialogInterface;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.Point;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Size;
import android.util.SparseIntArray;
import android.view.LayoutInflater;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.core.app.ActivityCompat;
import androidx.fragment.app.DialogFragment;
import androidx.fragment.app.Fragment;

import com.huawei.himindsporedemo.R;
import com.huawei.himindsporedemo.gallery.classify.MultiObjectResult;
import com.huawei.himindsporedemo.gallery.classify.TrackingMobile;

import java.io.File;
import java.io.FileNotFoundException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;

public class Camera2BasicFragment extends Fragment implements ActivityCompat.OnRequestPermissionsResultCallback {

    private static final String TAG = "Camera2BasicFragment";

    /**
     * The camera preview size will be chosen to be the smallest frame by pixel size capable of
     * containing a DESIRED_SIZE x DESIRED_SIZE square.
     */
    private static final int MINIMUM_PREVIEW_SIZE = 320;

    /**
     * Conversion from screen rotation to JPEG orientation.
     */
    private static final SparseIntArray ORIENTATIONS = new SparseIntArray();

    private static final int REQUEST_CAMERA_PERMISSION = 1;

    private static final String FRAGMENT_DIALOG = "dialog";

    static {
        ORIENTATIONS.append(Surface.ROTATION_0, 90);
        ORIENTATIONS.append(Surface.ROTATION_90, 0);
        ORIENTATIONS.append(Surface.ROTATION_180, 270);
        ORIENTATIONS.append(Surface.ROTATION_270, 180);
    }

    private static final int STATE_PREVIEW = 0;

    private static final int STATE_WAITING_LOCK = 1;

    private static final int STATE_WAITING_PRECAPTURE = 2;

    private static final int STATE_WAITING_NON_PRECAPTURE = 3;

    private static final int STATE_PICTURE_TAKEN = 4;

    private static final int MAX_PREVIEW_WIDTH = 1920;

    private static final int MAX_PREVIEW_HEIGHT = 1080;

    private Semaphore mCameraOpenCloseLock = new Semaphore(1);

    private long lastTrackerTime = 0, lastEndTime = 0;

    private MultiObjectResult multiObjectResult = new MultiObjectResult();

    private int mState = STATE_PREVIEW;

    private String mCameraId;

    private AutoFitTextureView mTextureView;

    private CameraCaptureSession mCaptureSession;

    private CameraDevice mCameraDevice;

    private Size mPreviewSize;

    /**
     * 相机和算法的的HandlerThread和 Handler
     */
    private HandlerThread mCameraHandlerThread, mMindsporeHandlerThread;

    private Handler mCameraHandler, mMindsporeHandler;

    private CameraManager cameraManager;

    private ImageReader mImageReader;

    private File mFile;

    private TrackingMobile mTrackingMobile = null;

    private CaptureRequest.Builder mPreviewRequestBuilder;

    private CaptureRequest mPreviewRequest;

    private boolean mFlashSupported;

    private boolean isPreBackgroundThreadPause;

    private int mSensorOrientation;

    public static final int W = 640;// 摄像头捕获的原始画面宽（原始数据旋转90°）

    public static final int H = 480;// 摄像头捕获的原始画面高

    /**
     * TextureView.SurfaceTextureListener
     * Texture的回调接口 进行打开相机
     */
    private TextureView.SurfaceTextureListener mSurfaceTextureListener = new TextureView.SurfaceTextureListener() {

        @Override
        public void onSurfaceTextureAvailable(SurfaceTexture texture, int width, int height) {
            openCamera(width, height);
        }

        @Override
        public void onSurfaceTextureSizeChanged(SurfaceTexture texture, int width, int height) {
            configureTransform(width, height);
        }

        @Override
        public boolean onSurfaceTextureDestroyed(SurfaceTexture texture) {
            return true;
        }

        @Override
        public void onSurfaceTextureUpdated(SurfaceTexture texture) {
        }

    };

    /**
     * 打开相机后的回调接口
     */
    private final CameraDevice.StateCallback mStateCallback = new CameraDevice.StateCallback() {

        @Override
        public void onOpened(@NonNull CameraDevice cameraDevice) {
            // This method is called when the ic_launcher is opened. We start ic_launcher preview here.
            if (cameraDevice != null) {
                mCameraOpenCloseLock.release();
                mCameraDevice = cameraDevice;
                createCameraPreviewSession();
            }
        }

        @Override
        public void onDisconnected(@NonNull CameraDevice cameraDevice) {
            if (cameraDevice != null) {
                mCameraOpenCloseLock.release();
                cameraDevice.close();
                mCameraDevice = null;
            }
        }

        @Override
        public void onError(@NonNull CameraDevice cameraDevice, int error) {
            if (cameraDevice != null) {
                mCameraOpenCloseLock.release();
                cameraDevice.close();
                mCameraDevice = null;
                if (null != getActivity()) {
                    getActivity().finish();
                }
            }
        }

    };

    private ImageReader.OnImageAvailableListener mOnImageAvailableListener =
            new ImageReader.OnImageAvailableListener() {

                @Override
                public void onImageAvailable(ImageReader reader) {
                    mFile = new File(getActivity().getExternalFilesDir(null), System.currentTimeMillis() + ".jpg");
                    // 得到数据帧，开始进行算法处理
                    try {
                        // 从ImageReader队列获取下一个图像
                        Image image = reader.acquireNextImage();
                        // 转格式,保存等操作
                        // 注意不用要关闭,否则会报错
                        image.close();
                    } catch (Exception e) {
                        Log.e(TAG, "onImageAvailable: " + e.toString());
                    }
                }
            };

    private CameraCaptureSession.CaptureCallback mCaptureCallback = new CameraCaptureSession.CaptureCallback() {

        private void process(CaptureResult result) {
            switch (mState) {
                case STATE_PREVIEW: {
                    // We have nothing to do when the ic_launcher preview is working normally.
                    break;
                }
                case STATE_WAITING_LOCK: {
                    Integer afState = result.get(CaptureResult.CONTROL_AF_STATE);
                    if (afState == null) {
                        captureStillPicture();
                    } else if (CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED == afState
                            || CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED == afState) {
                        // CONTROL_AE_STATE can be null on some devices
                        Integer aeState = result.get(CaptureResult.CONTROL_AE_STATE);
                        if (aeState == null || aeState == CaptureResult.CONTROL_AE_STATE_CONVERGED) {
                            mState = STATE_PICTURE_TAKEN;
                            captureStillPicture();
                        } else {
                            runPrecaptureSequence();
                        }
                    }
                    break;
                }
                case STATE_WAITING_PRECAPTURE: {
                    // CONTROL_AE_STATE can be null on some devices
                    Integer aeState = result.get(CaptureResult.CONTROL_AE_STATE);
                    if (aeState == null || aeState == CaptureResult.CONTROL_AE_STATE_PRECAPTURE
                            || aeState == CaptureRequest.CONTROL_AE_STATE_FLASH_REQUIRED) {
                        mState = STATE_WAITING_NON_PRECAPTURE;
                    }
                    break;
                }
                case STATE_WAITING_NON_PRECAPTURE: {
                    // CONTROL_AE_STATE can be null on some devices
                    Integer aeState = result.get(CaptureResult.CONTROL_AE_STATE);
                    if (aeState == null || aeState != CaptureResult.CONTROL_AE_STATE_PRECAPTURE) {
                        mState = STATE_PICTURE_TAKEN;
                        captureStillPicture();
                    }
                    break;
                }
            }
        }

        @Override
        public void onCaptureProgressed(@NonNull CameraCaptureSession session, @NonNull CaptureRequest request,
                                        @NonNull CaptureResult partialResult) {
            process(partialResult);
        }

        @Override
        public void onCaptureCompleted(@NonNull CameraCaptureSession session, @NonNull CaptureRequest request,
                                       @NonNull TotalCaptureResult result) {
            process(result);
        }

    };

    private final RecognitionCallback recognitionCallback;
    private final Size inputSize;

    /** The layout identifier to inflate for this Fragment. */

    private Camera2BasicFragment(final RecognitionCallback recognitionCallback,
                                 final Size inputSize) {
        this.recognitionCallback = recognitionCallback;
        this.inputSize = inputSize;
    }

    /**
     * Callback for Activities to use to initialize their data once the selected preview size is
     * known.
     */
    public interface RecognitionCallback {
        void onRecognitionCallback(String result, String time);
    }

    public static Camera2BasicFragment newInstance(
            final RecognitionCallback callback,
            final Size inputSize) {
        return new Camera2BasicFragment(callback, inputSize);
    }

    @Override
    public View onCreateView(LayoutInflater inflater, ViewGroup container, Bundle savedInstanceState) {
        return inflater.inflate(R.layout.fragment_camera2_basic2, container, false);
    }

    @Override
    public void onViewCreated(final View view, Bundle savedInstanceState) {
//        text_surfaceView = (DrawTextView) view.findViewById(R.id.text_sfv);
        mTextureView = (AutoFitTextureView) view.findViewById(R.id.texture2);
    }

    @Override
    public void onDetach() {
        super.onDetach();
        if (mTrackingMobile != null) {
            boolean ret = mTrackingMobile.unloadModel();
            Log.d(TAG, "卸载模型返回值: " + ret);
        }
    }

    @Override
    public void onActivityCreated(Bundle savedInstanceState) {
        super.onActivityCreated(savedInstanceState);
        // 启动引擎，加载模型
        try {
            mTrackingMobile = new TrackingMobile(getActivity());
        } catch (FileNotFoundException e) {
            e.printStackTrace();
        }
        // TODO: support Noah NPU model
        boolean ret = mTrackingMobile.loadModelFromBuf(getActivity().getAssets());
        Log.d(TAG, "加载模型返回值: " + ret);
       // mTrackingMobile.read_synset_words("494labels_en.txt");
        Log.d(TAG, "成功读取标签文件");
      ///  mTrackingMobile.read_threshold("threshold-494.txt");
        Log.d(TAG, "成功读取阈值文件");
    }

    @Override
    public void onResume() {
        super.onResume();
        initLooper();
        if (mTextureView.isAvailable()) {
            openCamera(mTextureView.getMeasuredWidth(), mTextureView.getMeasuredHeight());
            Log.d(TAG, "isAvailable: " + mTextureView.getWidth() + "--" + mTextureView.getHeight());
        } else {
            mTextureView.setSurfaceTextureListener(mSurfaceTextureListener);
        }
    }

    @Override
    public void onPause() {
        closeCamera();
        stopBackgroundThread();
        super.onPause();
    }

    /**
     * 设置相机和预览属性
     * @param width The width of available size for ic_launcher preview
     * @param height The height of available size for ic_launcher preview
     */
    @SuppressWarnings("SuspiciousNameCombination")
    private void setUpCameraOutputs(int width, int height) {
        // 获得所有摄像头的管理者CameraManager
        cameraManager = (CameraManager) getActivity().getSystemService(Context.CAMERA_SERVICE);
        CameraCharacteristics characteristics;

        try {
            for (String cameraId : cameraManager.getCameraIdList()) {
                characteristics = cameraManager.getCameraCharacteristics(cameraId);

                // demo只使用后置摄像头学习 目前不支持前置识别
                Integer facing = characteristics.get(CameraCharacteristics.LENS_FACING);
                if (facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT) {
                    continue;
                }

                // 获取摄像头支持的所有输出格式和尺寸的管理者StreamConfigurationMap
                StreamConfigurationMap map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                if (map == null) {
                    continue;
                }

                // 最大尺寸的图像捕捉 取摄像头支持的预览尺寸
                Size largest =
                        Collections.max(Arrays.asList(map.getOutputSizes(ImageFormat.JPEG)), new CompareSizesByArea());
                // 设置输出图片 目前给定30张
                mImageReader = ImageReader.newInstance(W, H, ImageFormat.JPEG, /* maxImages */30);
                mImageReader.setOnImageAvailableListener(mOnImageAvailableListener, mCameraHandler);


                // 相机获取的定位属性
                mSensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION);

                //设置预览图的大小  定位
                setPreviewSize(width, height, map, largest);

                //支持闪光灯
                Boolean available = characteristics.get(CameraCharacteristics.FLASH_INFO_AVAILABLE);
                mFlashSupported = available == null ? false : available;

                mCameraId = cameraId;
                return;
            }
        } catch (CameraAccessException e) {
            e.printStackTrace();
        } catch (NullPointerException e) {
            showToast(getString(R.string.camera_error));
        }
    }


    /**
     * 设置预览图像大小定位
     * @param width 宽
     * @param height 高
     * @param map  摄像头支持的所有输出格式和尺寸的管理者StreamConfigurationMap
     * @param largest  最大size
     */
    private void setPreviewSize(int width, int height, StreamConfigurationMap map, Size largest) {
        // Find out if we need to swap dimension to get the preview size relative to sensor coordinate.
        int displayRotation = getActivity().getWindowManager().getDefaultDisplay().getRotation();
        Log.d(TAG, "displayRotation: " + displayRotation);

        boolean swappedDimensions = false;
        if (Surface.ROTATION_0 == displayRotation || Surface.ROTATION_180 == displayRotation) {
            if (mSensorOrientation == 90 || mSensorOrientation == 270) {
                swappedDimensions = true;
            }
        } else if (Surface.ROTATION_90 == displayRotation || Surface.ROTATION_270 == displayRotation) {
            if (mSensorOrientation == 0 || mSensorOrientation == 180) {
                swappedDimensions = true;
            }
        }

        Point displaySize = new Point();
        getActivity().getWindowManager().getDefaultDisplay().getSize(displaySize);
        int rotatedPreviewWidth = width;
        int rotatedPreviewHeight = height;
        int maxPreviewWidth = displaySize.x;
        int maxPreviewHeight = displaySize.y;

        if (swappedDimensions) {
            rotatedPreviewWidth = height;
            rotatedPreviewHeight = width;
            maxPreviewWidth = displaySize.y;
            maxPreviewHeight = displaySize.x;
        }

        if (maxPreviewWidth > MAX_PREVIEW_WIDTH) {
            maxPreviewWidth = MAX_PREVIEW_WIDTH;
        }

        if (maxPreviewHeight > MAX_PREVIEW_HEIGHT) {
            maxPreviewHeight = MAX_PREVIEW_HEIGHT;
        }

        // Danger, W.R.! Attempting to use too large a preview size could exceed the ic_launcher
        // bus' bandwidth limitation, resulting in gorgeous previews but the storage of
        // garbage capture data.
        mPreviewSize = chooseOptimalSize(map.getOutputSizes(SurfaceTexture.class), rotatedPreviewWidth,
                rotatedPreviewHeight, maxPreviewWidth, maxPreviewHeight, largest);

        // We fit the aspect ratio of TextureView to the size of preview we picked.
        int orientation = getResources().getConfiguration().orientation;// manifest中方向已经写死
        if (orientation == Configuration.ORIENTATION_LANDSCAPE) {
            mTextureView.setAspectRatio(mPreviewSize.getWidth(), mPreviewSize.getHeight());
        } else {
            mTextureView.setAspectRatio(mPreviewSize.getHeight(), mPreviewSize.getWidth());
        }
    }

    /**
     * Given {@code choices} of {@code Size}s supported by a ic_launcher, choose the smallest one that
     * is at least as large as the respective texture view size, and that is at most as large as the
     * respective max size, and whose aspect ratio matches with the specified value. If such size
     * doesn't exist, choose the largest one that is at most as large as the respective max size,
     * and whose aspect ratio matches with the specified value.
     *
     * @param choices The list of sizes that the ic_launcher supports for the intended output
     *        class
     * @param textureViewWidth The width of the texture view relative to sensor coordinate
     * @param textureViewHeight The height of the texture view relative to sensor coordinate
     * @param maxWidth The maximum width that can be chosen
     * @param maxHeight The maximum height that can be chosen
     * @param aspectRatio The aspect ratio
     * @return The optimal {@code Size}, or an arbitrary one if none were big enough
     */
    protected Size chooseOptimalSize(Size[] choices, int textureViewWidth, int textureViewHeight, int maxWidth,
                                     int maxHeight, Size aspectRatio) {

        // Collect the supported resolutions that are at least as big as the preview Surface
        List<Size> bigEnough = new ArrayList<>();
        // Collect the supported resolutions that are smaller than the preview Surface
        List<Size> notBigEnough = new ArrayList<>();
        int w = aspectRatio.getWidth();
        int h = aspectRatio.getHeight();
        for (Size option : choices) {
            if (option.getWidth() <= maxWidth && option.getHeight() <= maxHeight
                    && option.getHeight() == option.getWidth() * h / w) {
                // if (option.getWidth() <= maxWidth && option.getHeight() <= maxHeight) {
                if (option.getWidth() >= textureViewWidth && option.getHeight() >= textureViewHeight) {
                    bigEnough.add(option);
                } else {
                    notBigEnough.add(option);
                }
            }
        }

        if (bigEnough.size() > 0) {
            return Collections.min(bigEnough, new CompareSizesByArea());
        } else if (notBigEnough.size() > 0) {
            return Collections.max(notBigEnough, new CompareSizesByArea());
        } else {
            Log.e(TAG, "Couldn't find any suitable preview size");
            return choices[0];
        }
    }


    /**
     * Opens the ic_launcher specified by {@link Camera2BasicFragment#mCameraId}.
     */
    /**
     * 打开照相机
     *
     * @param width 宽
     * @param height 高
     */
    protected void openCamera(int width, int height) {

        setUpCameraOutputs(width, height);
        configureTransform(width, height);
        try {
            if (!mCameraOpenCloseLock.tryAcquire(2500, TimeUnit.MILLISECONDS)) {
                throw new RuntimeException("Time out waiting to lock ic_launcher opening.");
            }
            //打开相机
            if (ActivityCompat.checkSelfPermission(getActivity(), Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
                // TODO: Consider calling
                //    ActivityCompat#requestPermissions
                // here to request the missing permissions, and then overriding
                //   public void onRequestPermissionsResult(int requestCode, String[] permissions,
                //                                          int[] grantResults)
                // to handle the case where the user grants the permission. See the documentation
                // for ActivityCompat#requestPermissions for more details.
                return;
            }
            cameraManager.openCamera(mCameraId, mStateCallback, mCameraHandler);
        } catch (CameraAccessException e) {
            e.printStackTrace();
        } catch (InterruptedException e) {
            throw new RuntimeException("Interrupted while trying to lock ic_launcher opening.", e);
        }
    }

    /**
     * Closes the current {@link CameraDevice}.
     */
    private void closeCamera() {
        try {
            mCameraOpenCloseLock.acquire();
            if (null != mCaptureSession) {
                mCaptureSession.close();
                mCaptureSession = null;
            }
            if (null != mCameraDevice) {
                mCameraDevice.close();
                mCameraDevice = null;
            }
            if (null != mImageReader) {
                mImageReader.close();
                mImageReader = null;
            }
        } catch (InterruptedException e) {
            throw new RuntimeException("Interrupted while trying to lock ic_launcher closing.", e);
        } finally {
            mCameraOpenCloseLock.release();
        }
    }

    private void initLooper() {
        // 创建HandlerThread,用"CAMERA2"标记
        mCameraHandlerThread = new HandlerThread("CAMERA2");
        // 启动线程
        mCameraHandlerThread.start();
        // 创建工作线程Handler
        mCameraHandler = new Handler(mCameraHandlerThread.getLooper());

        // 识别算法HandlerThread
        mMindsporeHandlerThread = new HandlerThread("MINDSPORE");
        mMindsporeHandlerThread.start();
        mMindsporeHandler = new Handler(mMindsporeHandlerThread.getLooper());
        mMindsporeHandler.post(periodicClassifyRunnable);
    }

    private Runnable periodicClassifyRunnable = new Runnable() {
        public void run() {
            synchronized (Camera2BasicFragment.this) {
                Bitmap bitmap = mTextureView.getBitmap();
                long timeBegin = System.currentTimeMillis();
                if (lastEndTime != 0) {
                    Log.d(TAG, "(hc_log) android classify,getBitmap time: " + (timeBegin - lastEndTime));
                }
                if (bitmap != null) {
                    long t3 = System.currentTimeMillis();
                    Log.d(TAG, "(hc_log) ImageData.getImageData time: " + (t3 - timeBegin));
                    long totalCost;
                    if (lastTrackerTime != 0) {
                        totalCost = System.currentTimeMillis() - lastTrackerTime;
                        Log.d(TAG, "android classify,classify相邻间隔时间: " + totalCost);
                    }
                    lastTrackerTime = System.currentTimeMillis();
                    multiObjectResult.clear();
                    Log.d(TAG, "going to invoke model: ");
                    // TODO: support Noah NPU model
                    String ret = mTrackingMobile.MindSpore_runnet(bitmap);
                    Log.d(TAG, "the prediction is:" + ret);


                    // 显示信息处理
                    String[] ret_seg = ret.split(";");
                    String display_info = "";
                    if (!ret.equals("")) {
                        for (int j = 0; j < ret_seg.length; ++j) {
                            String single_label_score = ret_seg[j];
                            String[] single_label_score_seg = single_label_score.split(":");
                            String label = single_label_score_seg[0];
                            float score = Float.parseFloat(single_label_score_seg[1]);
                            if (score > 0.5) {
                                display_info = display_info + label + ";";
                            }
                        }
                    }
                    long t4 = System.currentTimeMillis();
                    if (recognitionCallback != null){
                        recognitionCallback.onRecognitionCallback(ret,(t4 - lastTrackerTime) + "ms ");
                    }

                    if (multiObjectResult != null && multiObjectResult.hashMap.size() > 0) {
                        final MultiObjectResult temp_multiObjectResult = new MultiObjectResult();
                        for (String str : multiObjectResult.hashMap.keySet()) {
                            temp_multiObjectResult.hashMap.put(str, multiObjectResult.hashMap.get(str));
                        }
                    }
                    // Log.d(TAG, "画框: " + ret + " 画框耗时: " + (t5 - t1));
                    if (bitmap != null && !bitmap.isRecycled()) {
                        bitmap.recycle();
                    }
                }

                if (mMindsporeHandler != null && !isPreBackgroundThreadPause) {
                    mMindsporeHandler.post(periodicClassifyRunnable);
                    lastEndTime = System.currentTimeMillis();
                }
            }
        }
    };

    /**
     * 关闭线程和handler
     */
    private void stopBackgroundThread() {
        isPreBackgroundThreadPause = true;
        mCameraHandlerThread.quitSafely();
        mMindsporeHandlerThread.quitSafely();
        try {
            mCameraHandlerThread.join();
            mCameraHandlerThread = null;
            mCameraHandler.removeCallbacksAndMessages(null);
            mCameraHandler = null;

            mMindsporeHandlerThread.join();
            mMindsporeHandlerThread = null;
            mMindsporeHandler.removeCallbacksAndMessages(null);
            mMindsporeHandler = null;
        } catch (InterruptedException e) {
            e.printStackTrace();
        }
    }

    /**
     * 打开相机预览
     */
    private void createCameraPreviewSession() {
        try {
            SurfaceTexture texture = mTextureView.getSurfaceTexture();
            assert texture != null;
            // 设置预览大小
            texture.setDefaultBufferSize(mPreviewSize.getWidth(), mPreviewSize.getHeight());
            // This is the output Surface we need to start preview.
            Surface surface = new Surface(texture);

            // 设置捕获请求模式为预览
            mPreviewRequestBuilder = mCameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            mPreviewRequestBuilder.addTarget(surface);
            // mPreviewRequestBuilder.addTarget(mImageReader.getSurface()); //請慎重打開，否則會變卡
            // Here, we create a CameraCaptureSession for ic_launcher preview.
            mCameraDevice.createCaptureSession(Arrays.asList(surface, mImageReader.getSurface()),
                new CameraCaptureSession.StateCallback() {

                    @Override
                    public void onConfigured(@NonNull CameraCaptureSession cameraCaptureSession) {
                        // The ic_launcher is already closed
                        if (null == mCameraDevice) {
                            return;
                        }

                        // When the session is ready, we start displaying the preview.
                        mCaptureSession = cameraCaptureSession;
                        try {
                            // Auto focus should be continuous for ic_launcher preview.
                            mPreviewRequestBuilder.set(CaptureRequest.CONTROL_AF_MODE,
                                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                            // Flash is automatically enabled when necessary.
                            setAutoFlash(mPreviewRequestBuilder);

                            // Finally, we start displaying the ic_launcher preview.
                            mPreviewRequest = mPreviewRequestBuilder.build();
                            mCaptureSession.setRepeatingRequest(mPreviewRequest, mCaptureCallback, mCameraHandler);
                        } catch (CameraAccessException e) {
                            e.printStackTrace();
                        }
                    }

                    @Override
                    public void onConfigureFailed(@NonNull CameraCaptureSession cameraCaptureSession) {
                        showToast("Failed");
                    }
                }, null);
        } catch (CameraAccessException e) {
            e.printStackTrace();
        }
    }

    /**
     * Configures the necessary {@link Matrix} transformation to `mTextureView`.
     * This method should be called after the ic_launcher preview size is determined in
     * setUpCameraOutputs and also the size of `mTextureView` is fixed.
     *
     * @param viewWidth The width of `mTextureView`
     * @param viewHeight The height of `mTextureView`
     */
    protected void configureTransform(int viewWidth, int viewHeight) {
        Activity activity = getActivity();
        if (null == mTextureView || null == mPreviewSize || null == activity) {
            return;
        }
        int rotation = activity.getWindowManager().getDefaultDisplay().getRotation();
        Matrix matrix = new Matrix();
        RectF viewRect = new RectF(0, 0, viewWidth, viewHeight);
        RectF bufferRect = new RectF(0, 0, mPreviewSize.getHeight(), mPreviewSize.getWidth());
        float centerX = viewRect.centerX();
        float centerY = viewRect.centerY();
        if (Surface.ROTATION_90 == rotation || Surface.ROTATION_270 == rotation) {
            bufferRect.offset(centerX - bufferRect.centerX(), centerY - bufferRect.centerY());
            matrix.setRectToRect(viewRect, bufferRect, Matrix.ScaleToFit.FILL);
            float scale =
                Math.max((float) viewHeight / mPreviewSize.getHeight(), (float) viewWidth / mPreviewSize.getWidth());
            matrix.postScale(scale, scale, centerX, centerY);
            matrix.postRotate(90 * (rotation - 2), centerX, centerY);
        } else if (Surface.ROTATION_180 == rotation) {
            matrix.postRotate(180, centerX, centerY);
        }
        mTextureView.setTransform(matrix);
    }

    /**
     * Run the precapture sequence for capturing a still image. This method should be called when
     * we get a response in
     */
    private void runPrecaptureSequence() {
        try {
            // This is how to tell the ic_launcher to trigger.
            mPreviewRequestBuilder.set(CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER,
                CaptureRequest.CONTROL_AE_PRECAPTURE_TRIGGER_START);
            // Tell #mCaptureCallback to wait for the precapture sequence to be set.
            mState = STATE_WAITING_PRECAPTURE;
            mCaptureSession.capture(mPreviewRequestBuilder.build(), mCaptureCallback, mCameraHandler);
        } catch (CameraAccessException e) {
            e.printStackTrace();
        }
    }

    /**
     * Capture a still picture. This method should be called when we get a response in
     * {@link #mCaptureCallback} from both
     */
    private void captureStillPicture() {
        try {
            final Activity activity = getActivity();
            if (null == activity || null == mCameraDevice) {
                return;
            }
            // This is the CaptureRequest.Builder that we use to take a picture.
            final CaptureRequest.Builder captureBuilder =
                mCameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_STILL_CAPTURE);
            captureBuilder.addTarget(mImageReader.getSurface());

            // Use the same AE and AF modes as the preview.
            captureBuilder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
            setAutoFlash(captureBuilder);

            // Orientation
            int rotation = activity.getWindowManager().getDefaultDisplay().getRotation();
            captureBuilder.set(CaptureRequest.JPEG_ORIENTATION, getOrientation(rotation));

            CameraCaptureSession.CaptureCallback CaptureCallback = new CameraCaptureSession.CaptureCallback() {

                @Override
                public void onCaptureCompleted(@NonNull CameraCaptureSession session, @NonNull CaptureRequest request,
                    @NonNull TotalCaptureResult result) {
                    showToast("Saved: " + mFile);
                    Log.d(TAG, mFile.toString());
                    unlockFocus();
                }
            };

            mCaptureSession.stopRepeating();
            mCaptureSession.abortCaptures();
            mCaptureSession.capture(captureBuilder.build(), CaptureCallback, null);
        } catch (CameraAccessException e) {
            e.printStackTrace();
        }
    }

    /**
     * Retrieves the JPEG orientation from the specified screen rotation.
     *
     * @param rotation The screen rotation.
     * @return The JPEG orientation (one of 0, 90, 270, and 360)
     */
    private int getOrientation(int rotation) {
        return (ORIENTATIONS.get(rotation) + mSensorOrientation + 270) % 360;
    }

    /**
     * Unlock the focus. This method should be called when still image capture sequence is
     * finished.
     */
    private void unlockFocus() {
        try {
            // Reset the auto-focus trigger
            mPreviewRequestBuilder.set(CaptureRequest.CONTROL_AF_TRIGGER, CameraMetadata.CONTROL_AF_TRIGGER_CANCEL);
            setAutoFlash(mPreviewRequestBuilder);
            mCaptureSession.capture(mPreviewRequestBuilder.build(), mCaptureCallback, mCameraHandler);
            // After this, the ic_launcher will go back to the normal state of preview.
            mState = STATE_PREVIEW;
            mCaptureSession.setRepeatingRequest(mPreviewRequest, mCaptureCallback, mCameraHandler);
        } catch (CameraAccessException e) {
            e.printStackTrace();
        }
    }

    private void setAutoFlash(CaptureRequest.Builder requestBuilder) {
        if (mFlashSupported) {
            requestBuilder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON_AUTO_FLASH);
        }
    }

    /**
     * Toast弹出框
     * @param text 文字显示
     */
    protected void showToast(final String text) {
        final Activity activity = getActivity();
        if (activity != null) {
            activity.runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    Toast.makeText(activity, text, Toast.LENGTH_SHORT).show();
                }
            });
        }
    }


    /**
     * Compares two {@code Size}s based on their areas.
     */
    static class CompareSizesByArea implements Comparator<Size> {

        @Override
        public int compare(Size lhs, Size rhs) {
            // We cast here to ensure the multiplications won't overflow
            return Long.signum((long) lhs.getWidth() * lhs.getHeight() - (long) rhs.getWidth() * rhs.getHeight());
        }
    }


    /**
     * Shows OK/Cancel confirmation dialog about ic_launcher permission.
     */
    public static class ConfirmationDialog extends DialogFragment {

        @NonNull
        @Override
        public Dialog onCreateDialog(Bundle savedInstanceState) {
            final Fragment parent = getParentFragment();
            return new AlertDialog.Builder(getActivity()).setMessage(R.string.request_permission)
                .setPositiveButton(android.R.string.ok, new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        parent.requestPermissions(new String[] {Manifest.permission.CAMERA}, REQUEST_CAMERA_PERMISSION);
                    }
                })
                .setNegativeButton(android.R.string.cancel, new DialogInterface.OnClickListener() {
                    @Override
                    public void onClick(DialogInterface dialog, int which) {
                        Activity activity = parent.getActivity();
                        if (activity != null) {
                            activity.finish();
                        }
                    }
                })
                .create();
        }

    }
}
