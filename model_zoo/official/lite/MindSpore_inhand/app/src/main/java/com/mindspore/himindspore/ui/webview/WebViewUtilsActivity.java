/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.mindspore.himindspore.ui.webview;

import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.ProgressBar;

import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;

import com.mindspore.himindspore.R;

public class WebViewUtilsActivity extends AppCompatActivity {

    private WebView mWebView;
    private ProgressBar progressBar;
    private String mWebViewUtil = "";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_web_view_utils);
        initView();
    }

    private void initView() {
        String mMeThumbsup = getIntent().getStringExtra("MeThumbsup");
        String mMeOfficial = getIntent().getStringExtra("MeOfficial");
        String mMeCodeRepository = getIntent().getStringExtra("MeCodeRepository");
        String mMeProblemFeedback = getIntent().getStringExtra("MeProblemFeedback");
        progressBar = findViewById(R.id.progress);
        Toolbar mToolbar = findViewById(R.id.OneHour_toolbar);
        mToolbar.setNavigationOnClickListener(view -> finish());
        mWebView = findViewById(R.id.mWebView);
        mWebView.setWebViewClient(new WebViewClient());
        mWebView.getSettings().setJavaScriptEnabled(true);
        mWebView.getSettings().setDomStorageEnabled(true);
        mWebView.setWebChromeClient(new WebChromeClient(){
            @Override
            public void onProgressChanged(WebView view, int newProgress) {
                // TODO 自动生成的方法存根

                if(newProgress==100){
                    progressBar.setVisibility(View.GONE);
                }
                else{
                    progressBar.setVisibility(View.VISIBLE);
                    progressBar.setProgress(newProgress);
                }
            }
        });
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
            mWebView.getSettings().setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        }
        /*if (!mMeThumbsup.equals("")){
            mToolbar.setTitle(R.string.me_up_title);
            mWebView.loadUrl(MSLinkUtils.ME_STAR_URL);
        }else if (!mMeOfficial.equals("")){
            mToolbar.setTitle(R.string.me_official_title);
            mWebView.loadUrl(MSLinkUtils.BASE_URL);
        }else if (!mMeCodeRepository.equals("")){
            mToolbar.setTitle(R.string.me_official_code_title);
            mWebView.loadUrl(MSLinkUtils.ME_CODE_URL);
        }else if (!mMeProblemFeedback.equals("")){
            mToolbar.setTitle(R.string.me_qa_title);
            mWebView.loadUrl(MSLinkUtils.ME_HELP_URL);
        }*/

//        mWebView.loadUrl(MSLinkUtils.COLLEGE_MAIN_CLOUD);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        mWebView.removeAllViews();
        mWebView.destroy();
    }
}