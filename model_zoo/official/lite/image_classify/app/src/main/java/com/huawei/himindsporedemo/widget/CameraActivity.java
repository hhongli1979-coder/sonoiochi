/*
 * Copyright 2019 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.huawei.himindsporedemo.widget;

import android.Manifest;
import android.content.pm.PackageManager;
import android.media.Image.Plane;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.util.Size;
import android.view.Surface;
import android.view.View;
import android.view.ViewTreeObserver;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.UiThread;
import androidx.appcompat.app.AppCompatActivity;

import com.google.android.material.bottomsheet.BottomSheetBehavior;
import com.huawei.himindsporedemo.R;
import com.huawei.himindsporedemo.gallery.classify.RecognitionObjectBean;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

/**
 * The main interface of camera preview.
 * Using Camera 2 API.
 *
 */
public class CameraActivity extends AppCompatActivity implements Camera2BasicFragment.RecognitionCallback {

    private static final String TAG = "CameraActivity";

    private static final String BUNDLE_FRAGMENTS_KEY = "android:support:fragments";

    private static final Size DESIRED_PREVIEW_SIZE = new Size(640, 480);

    private static final int PERMISSIONS_REQUEST = 1;

    private static final String PERMISSION_CAMERA = Manifest.permission.CAMERA;

    private LinearLayout bottomSheetLayout;

    private LinearLayout gestureLayout;

    private BottomSheetBehavior<LinearLayout> sheetBehavior;

    protected TextView recognitionTextView, recognition1TextView, recognition2TextView, recognitionValueTextView,
            recognition1ValueTextView, recognition2ValueTextView;

    protected TextView frameValueTextView, cropValueTextView, cameraResolutionTextView, rotationTextView,
            inferenceTimeTextView;

    protected ImageView bottomSheetArrowImageView;

    @Override
    protected void onCreate(final Bundle savedInstanceState) {
        Log.d(TAG, "onCreate");

        if (savedInstanceState != null && this.clearFragmentsTag()) {
            // 重建时清除 fragment的状态
            savedInstanceState.remove(BUNDLE_FRAGMENTS_KEY);
        }
        super.onCreate(null);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        setContentView(R.layout.activity_camera);

        if (hasPermission()) {
            setFragment();
        } else {
            requestPermission();
        }

        bottomSheetLayout = findViewById(R.id.bottom_sheet_layout);
        gestureLayout = findViewById(R.id.gesture_layout);
        sheetBehavior = BottomSheetBehavior.from(bottomSheetLayout);
        bottomSheetArrowImageView = findViewById(R.id.bottom_sheet_arrow);

        ViewTreeObserver vto = gestureLayout.getViewTreeObserver();
        vto.addOnGlobalLayoutListener(new ViewTreeObserver.OnGlobalLayoutListener() {
            @Override
            public void onGlobalLayout() {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.JELLY_BEAN) {
                    gestureLayout.getViewTreeObserver().removeGlobalOnLayoutListener(this);
                } else {
                    gestureLayout.getViewTreeObserver().removeOnGlobalLayoutListener(this);
                }
                // int width = bottomSheetLayout.getMeasuredWidth();
                int height = gestureLayout.getMeasuredHeight();

                sheetBehavior.setPeekHeight(height);
            }
        });
        sheetBehavior.setHideable(false);

        sheetBehavior.setBottomSheetCallback(new BottomSheetBehavior.BottomSheetCallback() {
            @Override
            public void onStateChanged(@NonNull View bottomSheet, int newState) {
                switch (newState) {
                    case BottomSheetBehavior.STATE_EXPANDED:
                        bottomSheetArrowImageView.setImageResource(R.drawable.icn_chevron_down);
                        break;
                    case BottomSheetBehavior.STATE_COLLAPSED:
                    case BottomSheetBehavior.STATE_SETTLING:
                        bottomSheetArrowImageView.setImageResource(R.drawable.icn_chevron_up);
                        break;
                }
            }

            @Override
            public void onSlide(@NonNull View bottomSheet, float slideOffset) {
            }
        });

        recognitionTextView = findViewById(R.id.detected_item);
        recognitionValueTextView = findViewById(R.id.detected_item_value);
        recognition1TextView = findViewById(R.id.detected_item1);
        recognition1ValueTextView = findViewById(R.id.detected_item1_value);
        recognition2TextView = findViewById(R.id.detected_item2);
        recognition2ValueTextView = findViewById(R.id.detected_item2_value);

        frameValueTextView = findViewById(R.id.frame_info);
        cropValueTextView = findViewById(R.id.crop_info);
        cameraResolutionTextView = findViewById(R.id.view_info);
        rotationTextView = findViewById(R.id.rotation_info);
        inferenceTimeTextView = findViewById(R.id.inference_info);

    }


    @Override
    public void onRequestPermissionsResult(final int requestCode, final String[] permissions,
                                           final int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERMISSIONS_REQUEST) {
            if (allPermissionsGranted(grantResults)) {
                setFragment();
            } else {
                requestPermission();
            }
        }
    }

    private static boolean allPermissionsGranted(final int[] grantResults) {
        for (int result : grantResults) {
            if (result != PackageManager.PERMISSION_GRANTED) {
                return false;
            }
        }
        return true;
    }

    private boolean hasPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            return checkSelfPermission(PERMISSION_CAMERA) == PackageManager.PERMISSION_GRANTED;
        } else {
            return true;
        }
    }

    private void requestPermission() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            if (shouldShowRequestPermissionRationale(PERMISSION_CAMERA)) {
                Toast.makeText(CameraActivity.this, "Camera permission is required for this demo", Toast.LENGTH_LONG)
                        .show();
            }
            requestPermissions(new String[]{PERMISSION_CAMERA}, PERMISSIONS_REQUEST);
        }
    }


    protected void setFragment() {
        Camera2BasicFragment camera2Fragment =
                Camera2BasicFragment.newInstance(this, DESIRED_PREVIEW_SIZE);
        getSupportFragmentManager().beginTransaction()
                .replace(R.id.container, camera2Fragment)
                .commitAllowingStateLoss();

    }

    protected void fillBytes(final Plane[] planes, final byte[][] yuvBytes) {
        // Because of the variable row stride it's not possible to know in
        // advance the actual necessary dimensions of the yuv planes.
        for (int i = 0; i < planes.length; ++i) {
            final ByteBuffer buffer = planes[i].getBuffer();
            if (yuvBytes[i] == null) {
                Log.d(TAG, "Initializing buffer %d at size %d" + i + buffer.capacity());
                yuvBytes[i] = new byte[buffer.capacity()];
            }
            buffer.get(yuvBytes[i]);
        }
    }

    /*protected void readyForNextImage() {
        if (postInferenceCallback != null) {
            postInferenceCallback.run();
        }
    }*/

    protected int getScreenOrientation() {
        switch (getWindowManager().getDefaultDisplay().getRotation()) {
            case Surface.ROTATION_270:
                return 270;
            case Surface.ROTATION_180:
                return 180;
            case Surface.ROTATION_90:
                return 90;
            default:
                return 0;
        }
    }


    protected void showFrameInfo(String frameInfo) {
        frameValueTextView.setText(frameInfo);
    }

    protected void showCropInfo(String cropInfo) {
        cropValueTextView.setText(cropInfo);
    }

    protected void showCameraResolution(String cameraInfo) {
        cameraResolutionTextView.setText(cameraInfo);
    }

    protected void showRotationInfo(String rotation) {
        rotationTextView.setText(rotation);
    }

    protected void showInference(String inferenceTime) {
        inferenceTimeTextView.setText(inferenceTime);
    }


    @Override
    protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (outState != null && this.clearFragmentsTag()) {
            // Remove fragment.
            outState.remove(BUNDLE_FRAGMENTS_KEY);
        }
    }

    protected boolean clearFragmentsTag() {
        return true;
    }

    private List<RecognitionObjectBean> recognitionObjectBeanList;

    @Override
    public void onRecognitionCallback(String result, final String time) {
        if (recognitionObjectBeanList != null) {
            recognitionObjectBeanList.clear();
        } else {
            recognitionObjectBeanList = new ArrayList<>();
        }

        // Display information processing.
        if (!result.equals("")) {
            String[] resultArray = result.split(";");
            for (int i = 0; i < resultArray.length; i++) {
                String singleRecognitionResult = resultArray[i];
                String[] singleResult = singleRecognitionResult.split(":");
                float score = Float.parseFloat(singleResult[1]);
                if (score > 0.5) {
                    recognitionObjectBeanList.add(new RecognitionObjectBean(singleResult[0], score));
                }
            }
            Collections.sort(recognitionObjectBeanList, new Comparator<RecognitionObjectBean>() {
                @Override
                public int compare(RecognitionObjectBean t1, RecognitionObjectBean t2) {
                    return Float.compare(t2.getScore(), t1.getScore());
                }
            });
        }

        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                inferenceTimeTextView.setText(time);
                showResultsInBottomSheet(recognitionObjectBeanList);
            }
        });
    }


    @UiThread
    protected void showResultsInBottomSheet(List<RecognitionObjectBean> results) {
        if (results != null) {

            if (results.size() > 0 && results.get(0) != null) {
                RecognitionObjectBean recognition = results.get(0);
                recognitionTextView.setText(recognition.getName());
                recognitionValueTextView.setText(String.format("%.2f", (100 * recognition.getScore())) + "%");
            }
            if (results.size() > 1 && results.get(1) != null) {
                RecognitionObjectBean recognition1 = results.get(1);
                recognition1TextView.setText(recognition1.getName());
                recognition1ValueTextView
                        .setText(String.format("%.2f", (100 * recognition1.getScore())) + "%");
            }
            if (results.size() > 2 && results.get(2) != null) {
                RecognitionObjectBean recognition2 = results.get(2);
                recognition2TextView.setText(recognition2.getName());
                recognition2ValueTextView
                        .setText(String.format("%.2f", (100 * recognition2.getScore())) + "%");
            }

            /*RecognitionObjectBean recognition1 = results.get(1);
            if (recognition1 != null) {
                    recognition1TextView.setText(recognition1.getName());
                    recognition1ValueTextView
                            .setText(String.format("%.2f", (100 * recognition1.getScore())) + "%");
            }*/

            /*RecognitionObjectBean recognition2 = results.get(2);
            if (recognition2 != null) {
                    recognition2TextView.setText(recognition2.getName());
                    recognition2ValueTextView
                            .setText(String.format("%.2f", (100 * recognition2.getScore())) + "%");
            }*/
        }
    }

}
