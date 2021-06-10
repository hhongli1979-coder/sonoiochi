package com.huawei.flclient;

import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Date;
import java.util.List;
import java.util.Random;
import java.util.logging.Logger;

import static com.huawei.flclient.FLParameter.SLEEP_TIME;
import static java.lang.Integer.min;

public class Common {
    public static final String logTitle = "<FLClient> ";
    private static final Logger logger = Logger.getLogger(Common.class.toString());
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


    public static void setClassifierWeightName(List<String> classifierWeightName) {
      classifierWeightName.add("albert.pooler.weight");
      classifierWeightName.add("albert.pooler.bias");
      classifierWeightName.add("classifier.weight");
      classifierWeightName.add("classifier.bias");
      logger.info(addTag("classifierWeightName size: " + classifierWeightName.size()));
    }

    public static void setAlbertWeightName(List<String> albertWeightName) {
        albertWeightName.add("albert.encoder.embedding_hidden_mapping_in.weight");
        albertWeightName.add("albert.encoder.embedding_hidden_mapping_in.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.query.weight");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.query.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.key.weight");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.key.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.value.weight");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.attention.value.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.weight");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.dense.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.layernorm.gamma");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.attention.output.layernorm.beta");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.ffn.weight");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.ffn.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.weight");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.gamma");
        albertWeightName.add("albert.encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.beta");
        logger.info(addTag("albertWeightName size: " + albertWeightName.size()));
    }

    public static void sleep(long millis) {
        try {
            Thread.sleep(millis);                 //1000 milliseconds is one second.
        } catch (InterruptedException ex) {
            logger.severe(addTag("[sleep] catch InterruptedException: " + ex.getMessage()));
            Thread.currentThread().interrupt();
        }
    }

    public static long getWaitTime(String nextRequestTime) {

        Date date = new Date();
        long currentTime = date.getTime();
        long waitTime = 0;
        if (!nextRequestTime.equals(""))
            waitTime = Math.max(0,Long.valueOf(nextRequestTime) - currentTime);
        logger.info(addTag("[getWaitTime] next request time stamp: " + nextRequestTime + " current time stamp: " + currentTime));
        logger.info(addTag("[getWaitTime] waitTime: " + waitTime));
        return waitTime;
    }

    public static long startTime(String tag) {
        Date startDate = new Date();
        long startTime = startDate.getTime();
        logger.info(addTag("[start time] <" + tag + "> start time: "+startTime));
        return startTime;
    }

    public static void endTime(long start, String tag) {
        Date endDate = new Date();
        long endTime = endDate.getTime();
        logger.info(addTag("[end time] <" + tag + "> end time: "+endTime));
        logger.info(addTag("[interval time] <" + tag + "> interval time(ms): "+(endTime-start)));
    }

    public static ByteBuffer loadModelFile(String modelPath) {
        InputStream input = null;
        try {
            input = new FileInputStream(modelPath);
            byte[] bytes = new byte[input.available()];
            input.read(bytes);
            return ByteBuffer.allocateDirect(bytes.length).put(bytes);
        } catch (Exception e) {
            logger.severe(addTag("loadModelFile error: " + e.getMessage()));
        }
        return null;
    }

    public static String[] fileToList(String vocabFile) {
        Path path = Paths.get(vocabFile);
        List<String> allLines = null;
        try {
            allLines = Files.readAllLines(path, StandardCharsets.UTF_8);
        } catch (IOException e) {
            logger.severe(addTag("[SyncFLJob] catch IOException in fileToList: " + e.getMessage()));
            e.printStackTrace();
        }
        String[] vocal = new String[allLines.size()];
        for(int i=0;i<allLines.size();i++) {
            vocal[i] = allLines.get(i);
        }
        return vocal;
    }
    
    public static String addTag(String message){
        return logTitle + message;
    }

    public static boolean isAutoscaling(byte[] message, String autoscalingTag) {
        logger.info(addTag("[isAutoscaling] message: <" + (new String(message)).substring(0, min(message.length, 20)) + "> message size: <" + message.length +"> autoscalingTag: " + "< " + autoscalingTag + ">"));
        if ((new String(message)).contains(autoscalingTag))
            return true;
        else
            return false;
    }
}
