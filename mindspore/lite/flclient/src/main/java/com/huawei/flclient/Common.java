package com.huawei.flclient;

import java.util.Random;

public class Common {
    public static String generateUrl(boolean useElb, String ip, int port, int serverNum) {
        String url;
        if (useElb) {
            Random rand = new Random();
            int randomNum = rand.nextInt(100000) % serverNum + port;
            url = ip + String.valueOf(randomNum);
        } else {
            url = ip + String.valueOf(port);
        }
        return url;
    }
}
