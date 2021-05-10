package com.huawei.flclient.model;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

public class DataSet {

    public static List<Feature> init(String trainFile,String vocabFile,String idsFile,boolean trainMod) {
        // read train file
        CustomTokenizer customTokenizer = new CustomTokenizer();

        customTokenizer.init(vocabFile,idsFile,trainMod,true);
        Path path = Paths.get(trainFile);
        List<String> allLines = null;
        try {
            allLines = Files.readAllLines(path, StandardCharsets.UTF_8);
        } catch (IOException e) {
            e.printStackTrace();
        }
        List<String> examples = new ArrayList<>();
        List<String> labels = new ArrayList<>();
        for(String line:allLines) {
            String[] tokens= line.split(">>>");
            if(tokens.length != 2) {
                System.out.println("Input line ERROR");
                continue;
            }
            examples.add(tokens[1]);
            tokens = tokens[0].split("<<<");
            if(tokens.length != 2) {
                System.out.println("Input line ERROR");
                continue;
            }
            labels.add(tokens[1]);
        }

        List<Feature> features= new ArrayList<>(examples.size());
        for(int i=0;i< examples.size();i++) {
            List<Integer> tokens = customTokenizer.tokenize(examples.get(i),trainMod);
            Feature feature = customTokenizer.getFeatures(tokens,labels.get(i));
            if(trainMod) {
                customTokenizer.addRandomMaskAndReplace(feature,true,true);
            }
            features.add(feature);
        }
        return features;
    }
}