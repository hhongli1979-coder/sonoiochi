/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

package com.huawei.flclient.test;

import java.awt.BorderLayout;
import java.awt.Font;
import java.awt.GraphicsConfiguration;
import java.awt.GridLayout;
import java.awt.HeadlessException;
import java.awt.event.ActionEvent;
import java.awt.event.ActionListener;

import javax.swing.JButton;
import javax.swing.JFrame;
import javax.swing.JOptionPane;
import javax.swing.JPanel;

import com.huawei.flclient.FLClientStatus;
import com.huawei.flclient.FLLiteClient;

class Button extends JButton {
    private static final long serialVersionUID = 8928998285413354452L;

    public Button(String name) {
        super(name);
        Font f = new Font("宋体", Font.BOLD, 35);
        setFont(f);
    }
}

public class MultiLayout extends JFrame {
    private static final long serialVersionUID = 8634694481808599215L;
    private JPanel jp1;
    private Button getModelButton;
    private Button upModelButton;
    private Button startFLJobButton;
    private Button flRollButton;
    private FLLiteClient client;

    public MultiLayout() throws HeadlessException {
        super("Fereral Learning Demo");
        getModelButton = new Button("get_model");
        upModelButton = new Button("updat_emodel");
        startFLJobButton = new Button("start_fljob");
        flRollButton = new Button("test_all");

        jp1 = new JPanel();
        jp1.add(getModelButton);
        jp1.add(upModelButton);
        jp1.add(startFLJobButton);
        jp1.add(flRollButton);

        this.setSize(1300, 300);
        this.setLocation(1000, 500);
        this.setVisible(true);
        this.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        this.setLayout(new BorderLayout());
        this.add(jp1, BorderLayout.CENTER);
        jp1.setLayout(new GridLayout(1, 4));
    }

    public MultiLayout(GraphicsConfiguration gc) {
        super(gc);
    }

    public MultiLayout(String title) throws HeadlessException {
        super(title);
    }

    public MultiLayout(String title, GraphicsConfiguration gc) {
        super(title, gc);
    }

    public void setClient(FLLiteClient client) {
        this.client = client;
    }

    public void setListener() {
        getModelButton.addActionListener(new ActionListener() {

            @Override
            public void actionPerformed(ActionEvent arg0) {
                System.out.println("get model");

            }
        });
        upModelButton.addActionListener(new ActionListener() {

            @Override
            public void actionPerformed(ActionEvent arg0) {
                int epoch = 1;
                int batch_num = 1;
                FLClientStatus status = client.updateModel();
                if (status != FLClientStatus.SUCCESS) {
                    JOptionPane.showMessageDialog(null, "updata model failed!");
                }
            }
        });

        startFLJobButton.addActionListener(new ActionListener() {
            @Override
            public void actionPerformed(ActionEvent arg0) {
                System.out.println("start fl job");
                int epoch = 1;
                int batch_num = 1;
                client.startFLJob();
            }
        });

        flRollButton.addActionListener(new ActionListener() {

            @Override
            public void actionPerformed(ActionEvent arg0) {
                Runnable runnable = new Runnable() {
                    @Override
                    public void run() {
                        int epoch = 1;
                        int batch_num = 1;
                        while (true) {
                            client.startFLJob();
                            FLClientStatus status = client.checkStatus();
                            if (status == FLClientStatus.WAIT) {
                                try {
                                    Thread.sleep(1000);
                                } catch (InterruptedException e) {
                                    e.printStackTrace();
                                }
                            }
                            if (status == FLClientStatus.SUCCESS) {
                                // start do train
                                // update model
                            } else {
                                // do requst fl job again
                            }
                        }
                    }
                };
                runnable.run();
            }
        });
    }
}
