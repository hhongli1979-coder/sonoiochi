package java.com.mindspore.emojigame;

import android.app.Application;

import java.com.mindspore.MindSporeApi;

public class App extends Application {

    @Override
    public void onCreate() {
        super.onCreate();

        MindSporeApi.initialize(this);
    }

}
