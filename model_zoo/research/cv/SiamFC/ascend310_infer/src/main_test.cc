/**
 * 
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <sys/time.h>
#include <gflags/gflags.h>
#include <dirent.h>
#include <iostream>
#include <string>
#include <algorithm>
#include <iosfwd>
#include <vector>
#include <fstream>
#include <sstream>
#include <cmath>



#include <opencv2/opencv.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/objdetect/objdetect.hpp>
#include <opencv2/imgproc/types_c.h>
//#include <opencv2/imgcodecs.hpp>
//#include <opencv2/imgcodecs/legacy/constants_c.h>
#include "include/api/types.h"
#include "include/api/model.h"
#include "include/api/serialization.h"
#include "include/api/context.h"
#include "include/dataset/execute.h"
#include "include/dataset/transforms.h"
#include "include/dataset/vision.h"
#include "include/dataset/vision_ascend.h"
#include "inc/utils.h"

using mindspore::Serialization;
using mindspore::Model;
using mindspore::Context;
using mindspore::Status;
using mindspore::ModelType;
using mindspore::Graph;
using mindspore::GraphCell;
using mindspore::kSuccess;
using mindspore::MSTensor;
using mindspore::DataType;
using mindspore::dataset::Execute;
using mindspore::dataset::TensorTransform;
using mindspore::dataset::vision::Decode;
using mindspore::dataset::vision::Resize;
using mindspore::dataset::vision::Normalize;
using mindspore::dataset::vision::HWC2CHW;
using mindspore::dataset::transforms::TypeCast;
using namespace cv;
using namespace std;

DEFINE_string(model_path1, "/home/siamfc/rwh/model1.mindir", "model path");
DEFINE_string(model_path2, "/home/siamfc/rwh/model2_change.mindir", "model path");
DEFINE_int32(device_id, 0, "device id");
DEFINE_string(precision_mode, "allow_fp32_to_fp16", "precision mode");
DEFINE_string(op_select_impl_mode, "", "op select impl mode");
DEFINE_string(aipp_path, "./aipp.cfg", "aipp path");
DEFINE_string(device_target, "Ascend310", "device target");
DEFINE_string(seq_root_path, "/home/siamfc/rwh/OTB2013/","OTB route");//
std::vector<std::string> all_videos = { "Basketball", "Biker", "Bird1", "BlurBody", "BlurCar2",
                   "BlurFace", "BlurOwl", "Bolt", "Box", "Car1", "Car4",
                   "CarDark", "CarScale", "ClifBar", "Couple", "Crowds",
                   "David", "Deer", "Diving", "DragonBaby", "Dudek",
                   "Football", "Freeman4", "Girl", "Human3", "Human4",
                   "Human6", "Human9", "Ironman", "Jump", "Jumping",
                   "Liquor", "Matrix", "MotorRolling", "Panda", "RedTeam",
                   "Shaking", "Singer2", "Skating1", "Skating2", "Skiing",
                   "Soccer", "Surfer", "Sylvester", "Tiger2", "Trellis",
                   "Walking", "Walking2", "Woman" };
   // void hwc2chw(cv::InputArray src,cv::OutputArray dst){
	//int src_h = src.getMat().rows;
	//int src_w = src.getMat().cols;
	//int src_c = src.channels();
	//cv::Mat hw_c = src.getMat().reshape(1,src_h*src_w);
	//cout<<" hw_c.rows: "<<hw_c.rows<<" hw_c.cols: "<<hw_c.cols<<" hw_c.channels: "<<hw_c.channels()<<endl;
	//std::array<int,3>dims = {src_c,src_h,src_w};
	//cout <<" dims[0]: "<<dims[0]<<endl;
	//dst.create(3,&dims[0],CV_MAKETYPE(src.depth(),1));
	//cout<<" dst.channels: "<<dst.channels()<<" dst.size: "<<dst.size()<<endl;
	//cv::Mat dst_ld =dst.getMat().reshape(1,1,&dims[0]);
	//cv::transpose(hw_c,dst_ld);
	//}
     cv::Mat hwc2chw_self(Mat dst,size_t resize_detection){
	std::vector<float>dst_data;
	std::vector<cv::Mat>bgrChannels(3);
	cv::split(dst,bgrChannels);
	for(size_t i=0;i<bgrChannels.size();i++){
	std::vector<float>data = std::vector<float>(bgrChannels[i].reshape(1,1));
	dst_data.insert(dst_data.end(),data.begin(),data.end());
	}
	cv::Mat srcMat;
	srcMat = cv::Mat(dst_data,true);
	cv::Mat dst_img = srcMat.reshape(3,resize_detection);	
	return dst_img;
	}
    int main(int argc, char** argv) {
        gflags::ParseCommandLineFlags(&argc, &argv, true);
        if (RealPath(FLAGS_model_path1).empty()) {
        std::cout << "Invalid model" << std::endl;
        return 1;
    }
    auto context = std::make_shared<Context>();
    auto ascend310_info = std::make_shared<mindspore::Ascend310DeviceInfo>();
    ascend310_info->SetDeviceID(FLAGS_device_id);
    context->MutableDeviceInfo().push_back(ascend310_info);
    //set graph1
    Graph graph1;
    Status ret = Serialization::Load(FLAGS_model_path1, ModelType::kMindIR, &graph1);
    cout<<"Load model success"<<endl;
    if (ret != kSuccess) {
        std::cout << "Load model failed." << std::endl;
        return 1;
    }
    Model model1;
    Status ret_build = model1.Build(GraphCell(graph1),context);
    
    if (ret_build != kSuccess) {
        std::cout << "ERROR: Build failed." << std::endl;
        return 1;
    }else{
        cout<<"  Build success  "<<endl;
    }
    auto all_files = GetAllFiles(FLAGS_seq_root_path, all_videos[0]);
    if (all_files.empty()) {
        std::cout << "ERROR: no input data." << std::endl;
        return 1;
    }

    std::shared_ptr<TensorTransform> decode(new Decode());
    std::shared_ptr<TensorTransform> hwc2chw(new HWC2CHW());
    //Execute composeDecode({ decode, hwc2chw });
    //std::shared_ptr<TensorTransform>decode(new Decode());
    //std::shared_ptr<TensorTransform>hwc2chw(new HWC2CHW());    
    //std::shared_ptr<TensorTransform> typecast(new TypeCast(DataType::kNumberTypeFloat16));
    Execute  transformDecode({decode});
    Execute  transform({hwc2chw});
    //Execute  transformCast({typecast});
    //auto decode = Decode();
    //auto hwc2chw = HWC2CHW();
    //auto transform({decode,hwc2chw}); 
    std::map<double, double> costTime_map;
    size_t size_v = all_videos.size();
    
    const int none = 1;
    const int * one = &none;
    size_t s_one = 4;
    for (size_t  i = 0; i < size_v; ++i) {        
        auto dataset_path_txt = FLAGS_seq_root_path  +"/"+ all_videos[i] + "/" + "groundtruth_rect.txt";
        auto record_name = FLAGS_seq_root_path + "/siamfc/" + all_videos[i] + ".txt";
    
        std::vector<MSTensor> inputs_exemplar;
        std::vector<MSTensor> outputs_exemplar;
        std::vector<MSTensor> model_inputs = model1.GetInputs();
        auto all_files = GetAllFiles(FLAGS_seq_root_path, all_videos[i]);
        
        auto box = Getpos(dataset_path_txt);
        size_t size_s = all_files.size();
        float init_x = box[0]-1;
        float init_y = box[1]-1;
        float init_w = box[2];
        float init_h = box[3];
        float target_position[2] = { init_x + init_w/2,init_y+init_h/2 };
        float target_sz[2] = { init_w,init_h };
	cout<<" target_position[0] : "<<target_position[0]<<"target_position[1]: "<<target_position[1]<<endl;
	cout<<" target_sz[0]: "<<target_sz[0]<<" target_sz[1]: "<<target_sz[1]<<endl;
        cv::Mat src;
        cout<<all_files[0]<<endl;
        src = cv::imread(all_files[0], CV_LOAD_IMAGE_COLOR);
    	   
        cvtColor(src,src,CV_BGR2RGB);
        //src_read.release();
        float wc_z = init_w + 0.5 * (init_w + init_h);
        float hc_z = init_h + 0.5 * (init_w + init_h);
        float s_z = sqrt(wc_z * hc_z);
        float scale_z = 127 / s_z;
        cv::Mat exemplar_img = crop_and_pad(src, target_position[0], target_position[1], 127, s_z);
        auto temp_img_route = FLAGS_seq_root_path + "/temp/" +std::to_string(i)+ "0.jpg";
        
        cv::imwrite(temp_img_route, exemplar_img);
        //exemplar_img.release();
        
        //cout<<"write image success: " <<temp_img_route<<endl;
        mindspore::MSTensor image = ReadFileToTensor(temp_img_route);
        cout<<"read files to MSTensor"<<endl;
        auto imageDecode = MSTensor(); 
        transformDecode(image,&imageDecode);
        auto imageTransform = MSTensor();
	transform(imageDecode,&imageTransform);
	
        


        //cv::Mat exemplar_FLOAT;
        //exemplar_img.convertTo(exemplar_FLOAT,CV_32FC3);
	//cv::Mat exemplar;
        //exemplar = hwc2chw(exemplar_FLOAT,127);

	//cout<<"exemplar size: "<<exemplar.size()<<endl;
        //cout<<" exemplar.height: "<<exemplar.size().height<<" exemplar.width: "<<exemplar.size().width<<endl;        
	//cv::imwrite(temp_img_route, exemplar_img);

        //size_t size_buffer=exemplar.size().width*exemplar.size().height*4*3;
        
	//mindspore::MSTensor image("x",mindspore::DataType::kNumberTypeFloat32,
        //{static_cast<int64_t>(3),static_cast<int64_t>(127),static_cast<int64_t>(127)},exemplar.data,size_buffer);    
        
	//cout<<" Image first dimension :"<<image.Shape()[0]<<" second dimension: "<<image.Shape()[1]<<" third dimension: "<<image.Shape()[2]<<endl;
        
	//Status ret_decode=transformDecode(image,&image);

        //if(ret_decode!=kSuccess){
  	//cout<<"ERROR: Decode failed"<<endl;
	//}
        //else{
	//std::cout<<"Success  decode img"<<endl;
	//}
	
        //cout<<" Image first dimension :"<<image.Shape()[0]<<" second dimension: "<<image.Shape()[1]<<" third dimension: "<<image.Shape()[2]<<endl;
        //Status ret_transform = transform(image,&image);
        //if(ret_transform!=kSuccess){
        //   cout<<"ERROR: transform failed"<<endl;
        //   }
        //else{
        //   std::cout<<"transform img success"<<endl;
        // }
               
        

        //transformCast(image,&image);
        //cout<<"typeCast success"<<endl;
        std::vector<int64_t> shape = image.Shape();
   
        inputs_exemplar.emplace_back(model_inputs[0].Name(), model_inputs[0].DataType(), model_inputs[0].Shape(),
           imageDecode.Data().get(), imageDecode.DataSize());
        inputs_exemplar.emplace_back(model_inputs[1].Name(), model_inputs[1].DataType(), model_inputs[1].Shape(),
            one, s_one);
        Status ret_instance;
        ret_instance = model1.Predict(inputs_exemplar, &outputs_exemplar);//get exemplar img
        cout<<"output dimension : "<<outputs_exemplar[0].Shape()[0]<<" "<<outputs_exemplar[0].Shape()[1]<<" "<<outputs_exemplar[0].Shape()[2]<<endl;
	//cv::Mat test_mat;
	//void* data_exemplar = (void*)outputs_exemplar[0].Data().get();
        //test_mat = cv::Mat(6, 6, CV_32FC(256), data_exemplar);
 	//cv::Mat image_test_mat = test_mat.reshape(1);	
        //cout<<response_map[n].channels()<<endl;
        //double minValue_test = 0; 
        //double maxValue_test = 0;
        //cv::minMaxLoc(image_test_mat,&minValue_test,&maxValue_test,NULL,NULL);
        //cout<<"temp minValue: "<<minValue_test<<"   temp maxValue: "<<maxValue_test<<endl;
        
	
        if(ret_instance!=kSuccess){
	    cout<<" Failed predict"<<endl;
	}else{
            cout<<" Success predict"<<endl;	
	}
        float penalty[3] = { 0.9745, 1 ,0.9745 };
 
       
        cv::Mat hann;
        cv::createHanningWindow(hann, Size(16 * 17, 16 * 17), CV_32F);
        float sum_hann = sumMat(hann);
        cv::Mat cos_window = hann / sum_hann; //create hanning 
        float scales[3] = { 0.96385542 , 1.00, 1.0375 };//scale penalty
        float s_x = s_z + (255 - 127) / scale_z;
        float min_s_x = 0.2 * s_x;
        float max_s_x = 5 * s_x;
        float size_x_scales[3];
        for(int k = 0; k < 3; k++) {
		size_x_scales[k] = s_x * scales[k];
	}
        //load graph2
        Graph graph2;
	Status ret_graph2 = Serialization::Load(FLAGS_model_path2,ModelType::kMindIR,&graph2);
	if(ret_graph2!=kSuccess){
	  cout<<" load graph2 failed"<<endl;
	}else{
	  cout<<" load graph2 Success"<<endl;
	}
	Model model2;
	Status ret_build2 = model2.Build(GraphCell(graph2),context);
	if(ret_build2!=kSuccess){
	   cout<<" build graph2 failed"<<endl;
	}
	else{
	    cout<<" build graph2 Success"<<endl;
	}
	std::vector<MSTensor>model_inputs_instance = model2.GetInputs();
	std::vector<MSTensor> inputs;
        std::vector<MSTensor> outputs;

        for (size_t j = 1; j < size_s; j++) {
            //struct timeval start;
            //struct timeval end;
            //double startTime_ms;
            //double endTime_ms;
            //std::cout << "Start predict input files:" << all_files[j] << std::endl;
            cout<<" temp files name: "<<all_files[j]<<endl;
            cv::Mat src;
            src = cv::imread(all_files[j], CV_LOAD_IMAGE_COLOR);
	    cout<< "read instance success"<<endl;
            //cv::Scalar  img_mean = cv::mean(src);//instance mean 
            cv::cvtColor(src, src, CV_BGR2RGB);
            //float wc_z = init_w + 0.5 * (init_w + init_h);
            //float hc_z = init_h + 0.5 * (init_w + init_h);
            //float s_z = sqrt(wc_z * hc_z);
            //float scale_z = 127 / s_z;
            cv::Mat exemplar_img[3];
	   
            MSTensor inputs_instance[3];
            cv::Mat response_map[3];
            double response_map_max[3];
	    Status ret_instance;
	    
	    cout<<" target position x :"<<target_position[0]<<"  target_positon y: "<<target_position[1]<<" temp s_x :"<<s_x<<endl;
            for (int n = 0; n < 3; n++) {
                std::vector<MSTensor> input_exemplar;
                std::vector<MSTensor> output_exemplar;
                exemplar_img[n] = crop_and_pad(src, target_position[0], target_position[1], 255, size_x_scales[n]);
		//
                auto temp_img_route_n = FLAGS_seq_root_path + "/temp/" + std::to_string(i) + std::to_string(j) + std::to_string(n) + ".jpg";
		//cout<<temp_img_route_n<<endl;
                cv::imwrite(temp_img_route_n, exemplar_img[n]);
                inputs_instance[n] = ReadFileToTensor(temp_img_route_n);
                //composeDecode(inputs_instance[n], &inputs_instance[n]);
                transformDecode(inputs_instance[n], &inputs_instance[n]);
                transform(inputs_instance[n], &inputs_instance[n]);
                
		//cv::Mat exemplar_img_FLOAT;
	        //exemplar_img[n].convertTo(exemplar_img_FLOAT,CV_32FC3);

                //cv::Mat  pyramid_instance; 
		//pyramid_instance = hwc2chw(exemplar_img_FLOAT,255);
		
		//size_t size_buffer_instance = pyramid_instance.size().width*pyramid_instance.size().height*3*4;	
		//mindspore::MSTensor temp_instance("y",mindspore::DataType::kNumberTypeFloat32,{static_cast<int64_t>(3),static_cast<int64_t>(255),static_cast<int64_t>(255)},
		//pyramid_instance.data,size_buffer_instance);		
		
		
                input_exemplar.emplace_back(model_inputs_instance[0].Name(), model_inputs_instance[0].DataType(), model_inputs_instance[0].Shape(),
                    outputs_exemplar[0].Data().get(), outputs_exemplar[0].DataSize());
                input_exemplar.emplace_back(model_inputs_instance[1].Name(), model_inputs_instance[1].DataType(), model_inputs_instance[1].Shape(),
                    inputs_instance[n].Data().get(), inputs_instance[n].DataSize());

                ret_instance = model2.Predict(input_exemplar, &output_exemplar);
		if(ret_instance!=kSuccess){
		  cout<<"failed predict instance"<<endl;
		}else{
		  cout<<"success predict instance"<<endl;
		}
		
		
		//cout<<"output_exemplar dimension :" <<output_exemplar[0].Shape()[0]<<" "<<output_exemplar[0].Shape()[1]<<" "<<output_exemplar[0].Shape()[2]<<" "<<output_exemplar[0].Shape()[3]<<endl;
		
                void* data = (void*)output_exemplar[0].Data().get();
                response_map[n] = cv::Mat(17, 17, CV_32FC1, data);
	
		//cout<<response_map[n].channels()<<endl;
		double minValue = 0;
		double maxValue = 0;
		cv::minMaxLoc(response_map[n],&minValue,&maxValue,NULL,NULL);
		cout<<"temp minValue: "<<minValue<<"   temp maxValue: "<<maxValue<<endl;
                cv::resize(response_map[n], response_map[n], Size(272, 272), 0, 0, cv::INTER_CUBIC);
                
                //double minValue = 0;
                //double maxValue = 0;
                cv::minMaxLoc(response_map[n], &minValue, &maxValue,NULL,NULL);
		//cout<<"temp minValue: "<<minValue<<"   temp maxValue: "<<maxValue<<endl;
                response_map_max[n] = maxValue * penalty[n];
            }
            int scale_index = std::max_element(response_map_max, response_map_max + 3) - response_map_max;
	    cout<<"temp scale_index: "<<scale_index<<endl;
            cv::Mat response_map_up = response_map[scale_index];
            double minValue_response = 0;
            double maxValue_response = 0;
            cv::minMaxLoc(response_map_up, &minValue_response, &maxValue_response);
	    cout<<"temp minValue_response: "<<minValue_response<<"   temp maxvalue_response:"<<maxValue_response<<endl;
            response_map_up = response_map_up - minValue_response;
            float sum_response = sumMat(response_map_up);
            response_map_up = response_map_up / sum_response;
            response_map_up = (1 - 0.176) * response_map_up + 0.176 * cos_window;
            cv::Point maxLoc;
            cv::minMaxLoc(response_map_up, NULL, NULL, NULL, &maxLoc);
            maxLoc.x -= 271 / 4;
            maxLoc.y -= 271 / 4;
	    //cout<<" maxLoc.x: "<<maxLoc.x<<"  maxLoc.y: "<<maxLoc.y<<endl;
            float scale = scales[scale_index];
            maxLoc.x = maxLoc.x * (s_x * scale) / 255;
            maxLoc.y = maxLoc.y * (s_x * scale) / 255;
            cout<<" maxLoc.x: "<<maxLoc.x<<" maxLoc.y: "<<maxLoc.y<<endl;	    
            target_position[0] += maxLoc.y;
            target_position[1] += maxLoc.x;
            s_x *= (0.41 + 0.59 * scale);
            s_x = max(min_s_x, min(max_s_x, s_x));
            target_sz[0] *= (0.41 + 0.59 * scale);
	    target_sz[1] *= (0.41 + 0.59 * scale);
            float box[4] = { target_position[0] + 1 - (target_sz[0]) / 2,
                             target_position[1] + 1 - (target_sz[1]) / 2,
                             target_sz[0],
                             target_sz[1]
            };
	    cout<<" box[0]:"<< box[0]<<" box[1]:"<<box[1]<<" box[2]:"<<box[2]<<" box[3]:"<<box[3]<<endl;
            //DIR* dir;
            //if ((dir = opendir(record_name.c_str())) == NULL) {
            //    _mkdir(record_name.c_str());
            //}

            ofstream outfile;
            outfile.open(record_name);
            outfile << box[0] << "," << box[1] << "," << box[2] << "," << box[3] << std::endl;

            //startTime_ms = (1.0 * start.tv_sec * 1000000 + start.tv_usec) / 1000;
            //endTime_ms = (1.0 * end.tv_sec * 1000000 + end.tv_usec) / 1000;
            //costTime_map.insert(std::pair<double, double>(startTime_ms, endTime_ms));
            WriteResult(all_files[i], outputs);
        }
    }

    double average = 0.0;
    int infer_cnt = 0;

    for (auto iter = costTime_map.begin(); iter != costTime_map.end(); iter++) {
        double diff = 0.0;
        diff = iter->second - iter->first;
        average += diff;
        infer_cnt++;
    }
    average = average / infer_cnt;
    std::stringstream timeCost;
    timeCost << "NN inference cost average time: " << average << " ms of infer_count " << infer_cnt << std::endl;
    std::cout << "NN inference cost average time: " << average << "ms of infer_count " << infer_cnt << std::endl;
    std::string file_name = "./time_Result" + std::string("/test_perform_static.txt");
    std::ofstream file_stream(file_name.c_str(), std::ios::trunc);
    file_stream << timeCost.str();
    file_stream.close();
    costTime_map.clear();
    return 0;
}
