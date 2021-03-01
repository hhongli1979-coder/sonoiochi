package com.mindspore.himindspore.ui.main;

import android.os.Bundle;
import android.view.View;
import android.webkit.WebSettings;
import android.webkit.WebView;

import androidx.appcompat.app.AppCompatActivity;

import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.himindspore.R;

public class PrivacyPolicyActivity extends AppCompatActivity {

    private static final String TAG = PrivacyPolicyActivity.class.getSimpleName();

    private WebView mWebView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_privacy_policy);

        initView();
    }

    private void initView() {
        findViewById(R.id.w_back).setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                finish();
            }
        });
        mWebView = findViewById(R.id.mWebView);
        WebSettings wSet = mWebView.getSettings();
        wSet.setJavaScriptEnabled(true);
        // 打开本包内asset目录下的index.html文件
        mWebView.loadUrl(MSLinkUtils.USER_PRIVACY_RULES);

    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        mWebView.removeAllViews();
        mWebView.destroy();
    }
}