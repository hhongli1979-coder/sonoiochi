/**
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

#include "minddata/dataset/audio/kernels/spectrogram_op.h"

#include "minddata/dataset/core/tensor.h"
#include "minddata/dataset/core/tensor_shape.h"
#include "minddata/dataset/core/tensor_row.h"

namespace mindspore {
namespace dataset {

    int n_columns_;
    double pi = 3.1415926535897932;

     double I0( double alpha ){
        double  J = 1.0,K = alpha / 2.0,iOld = 1.0,iNew;
        // Use series expansion definition of Bessel.   一般取20项就可以达到精度了
        for(int i=1; i<20; ++i ){
            J *= K/i;
            iNew = iOld + J*J;
            iOld = iNew;
        }
        return iNew;
    }

     std::vector<double>  blackman(int M,bool sym = true){
        std::vector<double> win(M);
        for(int i=0;i<M;i++){
            win[i]=0.42-0.5*std::cos(2*pi*i/M)+0.08*std::cos(4*pi*i/M);
//            std::cout<<"win:  "<<win[i]<<std::endl;
        }
        return win;
    }

    std::vector<double>  hamming(int M,bool sym = true){
        std::vector<double> win(M);
        for(int i=0;i<M;i++){
            win[i] = 0.54-0.46*std::cos(2*pi*i/M);
//            std::cout<<"win:  "<<win[i]<<std::endl;
        }
        return win;
    }

    std::vector<double>  hann(int M,bool sym = true){
        std::vector<double> win(M);
        for(int i=0;i<M;i++){
            win[i]=0.5-0.5*std::cos(2*pi*i/M);
//            std::cout<<"win:  "<<win[i]<<std::endl;
        }
        return win;
    }

    std::vector<double>  bartlett(int M,bool sym = true){
        std::vector<double> win(M);
        for(int i=0;i<M;i++){
            win[i]=(2.0/M)*(M/2.0-std::abs(i-M/2.0));
//            std::cout<<"win:  "<<win[i]<<std::endl;
        }
        return win;
    }

    std::vector<double>  kaiser(int M,double alpha,bool sym = true){
        std::vector<double> win(M);
        win[0] = 0;
     for( int i=1; i<(M+1)/2; ++i )
    {
        double beta = 2*alpha * double(std::sqrt((i-1)*(M-i-1.0))/(M-2.0));
        win[i] = I0(beta) / I0(alpha);
        win[M-i-1] = win[i];
    }
//    for(int i=0;i<M;i++){
//            std::cout<<"win:  "<<win[i]<<std::endl;
//        }
        return win;
    }

 std::vector<double> Pad(std::vector<double> input,int pad,std::string pad_mode = "reflect"){
	if(pad==0)
		return input;
	int x =pad*2+input.size();
	std::vector<double> output(x);
	if(pad_mode =="reflect"){
		for(int i = 0;i<pad;i++){
			output[pad-1-i] = input[i+1];
			output[input.size()+pad+i] = input[input.size()-i-2];
			}
		for(int i = pad;i<x-pad;i++){
			output[i] = input[i-pad];
			}
	}else if(pad_mode == "replicate"){
		for(int i = 0;i<pad;i++){
			output[i] = input[0];
			output[x-i-1] = input[input.size()-1];
			}
		for(int i = pad;i<x-pad;i++){
			output[i] = input[i-pad];
			}
	}
	else{
		for(int i = 0;i<pad;i++){
			output[i] = 0.;
			output[x-i-1] = 0.;
			}
		for(int i = pad;i<x-pad;i++){
			output[i] = input[i-pad];
			}
		};
	return output;
 }

 std::vector < std::vector < double> > Pad2D(std::vector < std::vector < double> > input,int pad,std::string pad_mode = "reflect"){
	if(pad==0)
		return input;
	int x =pad*2+input[0].size();
	int rol = input.size();
	std::vector < std::vector < double> > output(rol,std::vector < double >(x));
	if(pad_mode =="reflect"){
		for(int i = 0;i<pad;i++){
		    for(int j=0;j<rol;j++){
                output[j][pad-1-i] = input[j][i+1];
                output[j][input[0].size()+pad+i] = input[j][input[0].size()-i-2];
                }
			}
		for(int i = pad;i<x-pad;i++){
		    for(int j=0;j<rol;j++){
			output[j][i] = input[j][i-pad];
			}
		}
	}else{
		for(int i = 0;i<pad;i++){
		    for(int j=0;j<rol;j++){
                output[j][i] = 0.;
                output[j][x-i-1] = 0.;
            }
		}
		for(int i = pad;i<x-pad;i++){
                for(int j=0;j<rol;j++){
                output[j][i] = input[j][i-pad];
                }
            }
		};
	return output;
 }

  //  template <typename double>
    std::vector<double> window_function( const std::string wnName, int M,bool sym = true)
    {
        if( wnName == "Bartlett" || wnName == "bartlett")
            return bartlett( M ,sym );
        else if( wnName == "Hanning" || wnName == "hanning")
            return hann( M ,sym);
        else if( wnName == "Hamming" || wnName == "hamming")
            return hamming( M ,sym);
        else if( wnName == "Blackman" || wnName == "blackman" )
            return blackman( M ,sym);
        else
        {
            return std::vector<double> (0);
        }
    }

   // template <typename double>
    std::vector<double> window_function( const std::string wnName, int M, double beta,bool sym = true)
    {
        if( wnName=="Kaiser" || wnName == "kaiser")
            return kaiser( M, beta,sym );
        else
        {
            return std::vector<double> (0);
        }
    }

std::shared_ptr<Tensor> stft(std::shared_ptr<Tensor> &input,int n_fft,std::vector<double> win,int win_length,int hop_length,int n_columns,bool normalized,float power){
        std::shared_ptr<Tensor> spec_f;
        if(input->Rank() == 2)
            Tensor::CreateEmpty(TensorShape ({input->shape()[0],n_fft/2+1,n_columns,2}),input->type(),&spec_f);
        else Tensor::CreateEmpty(TensorShape ({n_fft/2+1,n_columns,2}),input->type(),&spec_f);
        int shape_;
        shape_ = input->shape()[-1];
        std::vector <double> input_for_window(shape_);
//        std::vector < std::vector < double > > input_for_windowR2(input->shape()[0],std::vector< double >(shape_));
//        double input_for_windowR2
        if(input->Rank() == 1){
            for(int i=0;i<shape_;i++){
                    input->GetItemAt(&input_for_window[i],{i});
                }
        }
//        else{
//            for(int j=0;j<input->shape()[0];j++){
//                for(int i=0;i<shape_;i++){
//                        input->GetItemAt(&input_for_windowR2[j][i],{j,i});
//                }
//            }
//        }
        std::vector<double> view_and_real(2,0);
        if(input->Rank() != 2){
            for(int i=0;i<(n_fft/2+1);i++){
                for(int j=0;j<n_columns;j++){
                    for(int k=0;k<=win_length-1;k++){
                        view_and_real[0] += win[k]*input_for_window[j*hop_length+k]*cos(2.0*pi*i*k/win_length);
                        view_and_real[1] += -win[k]*input_for_window[j*hop_length+k]*std::sin(2.0*pi*i*k/win_length);
                    }
                    spec_f->SetItemAt({i,j,0},view_and_real[0]);
                    spec_f->SetItemAt({i,j,1},view_and_real[1]);
                    view_and_real[0] = 0;
                    view_and_real[1] = 0;
                }
            }
        }else{
        for(int r=0;r<input->shape()[0];r++){
            std::vector <double> input_for_windowR2(shape_);
            for(int l=0;l<shape_;l++){
                input->GetItemAt(&input_for_windowR2[l],{r,l});
            }
            for(int i=0;i<(n_fft/2+1);i++){
                    for(int j=0;j<n_columns;j++){
                        for(int k=0;k<=win_length-1;k++){
                            view_and_real[0] += win[k]*input_for_windowR2[j*hop_length+k]*cos(2.0*pi*i*k/win_length);
                            view_and_real[1] += -win[k]*input_for_windowR2[j*hop_length+k]*std::sin(2.0*pi*i*k/win_length);
                        }
                        spec_f->SetItemAt({r,i,j,0},view_and_real[0]);
                        spec_f->SetItemAt({r,i,j,1},view_and_real[1]);
                        view_and_real[0] = 0;
                        view_and_real[1] = 0;
                    }
                }
            }
        }

        if(normalized){
            double sum = 0;
            for(int i=0;i<win_length;i++)
                sum += win[i]*win[i];
            sum = std::sqrt(sum);
            std::vector<double> spec_normalized(2,0);
            if(input->Rank() ==1){
                    for(int i=0;i<(n_fft/2+1);i++){
                        for(int j=0;j<n_columns;j++){
                            spec_f->GetItemAt(&spec_normalized[0],{i,j,0});
                            spec_f->GetItemAt(&spec_normalized[1],{i,j,1});
                            spec_f->SetItemAt({i,j,0},spec_normalized[0]/sum);
                            spec_f->SetItemAt({i,j,1},spec_normalized[1]/sum);
        //                std::cout<<"i  "<<i<<"j    "<<j<<"spec_f    "<<spec_normalized[0]<<"    "<<spec_normalized[1]<<std::endl;
        //                std::cout<<"i  "<<i<<"j    "<<j<<"spec_f    "<<spec_normalized[0]/sum<<"    "<<spec_normalized[1]/sum<<std::endl;
                        }
                    }
            }else{
                for(int r=0;r<input->shape()[0];r++){
                    for(int i=0;i<(n_fft/2+1);i++){
                        for(int j=0;j<n_columns;j++){
                            spec_f->GetItemAt(&spec_normalized[0],{r,i,j,0});
                            spec_f->GetItemAt(&spec_normalized[1],{r,i,j,1});
                            spec_f->SetItemAt({r,i,j,0},spec_normalized[0]/sum);
                            spec_f->SetItemAt({r,i,j,1},spec_normalized[1]/sum);
        //                std::cout<<"i  "<<i<<"j    "<<j<<"spec_f    "<<spec_normalized[0]<<"    "<<spec_normalized[1]<<std::endl;
        //                std::cout<<"i  "<<i<<"j    "<<j<<"spec_f    "<<spec_normalized[0]/sum<<"    "<<spec_normalized[1]/sum<<std::endl;
                        }
                    }
                }
            }
        }
        if(power != 0){
        std::shared_ptr<Tensor> spec_p;
        if(input->Rank() ==1)
            Tensor::CreateEmpty(TensorShape ({n_fft/2+1,n_columns}),input->type(),&spec_p);
        else    Tensor::CreateEmpty(TensorShape ({input->shape()[0],n_fft/2+1,n_columns}),input->type(),&spec_p);
        std::vector<double> spec_power(2,0);
            if(power == 1){
            if(input->Rank() ==1){
                for(int i=0;i<(n_fft/2+1);i++){
                    for(int j=0;j<n_columns;j++){
                        spec_f->GetItemAt(&spec_power[0],{i,j,0});
                        spec_f->GetItemAt(&spec_power[1],{i,j,1});
                        spec_p->SetItemAt({i,j},std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)));
    //                    std::cout<<"i  "<<i<<"j    "<<j<<"spec_p    "<<std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0))<<std::endl;
    //                    std::cout<<"spec_p_power    "<<std::pow(std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)),power)<<std::endl;
                        }
                    }
            }else{
            for(int r=0;r<input->shape()[0];r++){
                for(int i=0;i<(n_fft/2+1);i++){
                    for(int j=0;j<n_columns;j++){
                        spec_f->GetItemAt(&spec_power[0],{r,i,j,0});
                        spec_f->GetItemAt(&spec_power[1],{r,i,j,1});
                        spec_p->SetItemAt({r,i,j},std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)));
    //                    std::cout<<"i  "<<i<<"j    "<<j<<"spec_p    "<<std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0))<<std::endl;
    //                    std::cout<<"spec_p_power    "<<std::pow(std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)),power)<<std::endl;
                        }
                    }
                }
            }
            return spec_p;
            }
        if(input->Rank() ==1){
         for(int i=0;i<(n_fft/2+1);i++){
            for(int j=0;j<n_columns;j++){
                spec_f->GetItemAt(&spec_power[0],{i,j,0});
                spec_f->GetItemAt(&spec_power[1],{i,j,1});
                spec_p->SetItemAt({i,j},std::pow(std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)),power));
//                std::cout<<"i  "<<i<<"j    "<<j<<"spec_p    "<<std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0))<<std::endl;
//                std::cout<<"spec_p_power    "<<std::pow(std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)),power)<<std::endl;
                }
            }
        }else{
        for(int r=0;r<input->shape()[0];r++){
         for(int i=0;i<(n_fft/2+1);i++){
            for(int j=0;j<n_columns;j++){
                spec_f->GetItemAt(&spec_power[0],{r,i,j,0});
                spec_f->GetItemAt(&spec_power[1],{r,i,j,1});
                spec_p->SetItemAt({r,i,j},std::pow(std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)),power));
//                std::cout<<"i  "<<i<<"j    "<<j<<"spec_p    "<<std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0))<<std::endl;
//                std::cout<<"spec_p_power    "<<std::pow(std::sqrt(std::pow(spec_power[0],2.0)+std::pow(spec_power[1],2.0)),power)<<std::endl;
                    }
                }
            }
        }
        return spec_p;
        }
        return spec_f;
    }

    Status spectrogram(
        const std::shared_ptr<Tensor> &input,
        std::shared_ptr<Tensor> *output,
        int pad,
        std::string window,
        int n_fft,
        int hop_length,
        int win_length,
        float power,
        bool normalized){
    // 进行具体的数据处理
    // 将结果赋值给输出
    //get the windows
    std::vector <double> fft_window;
    int shape_;
    shape_ = input->shape()[-1];
    std::vector <double> input_data_vector(shape_);
//    std::vector < std::vector < double > > input_data_vector_R2 (input->shape()[0],std::vector<double>(shape_));
    if(n_fft > shape_+pad*2){
        int l =shape_+pad*2;
        std::string err_msg ="expected  0 < n_fft < =  "+std::to_string(l)+"  !!!";
        MS_LOG(ERROR) << err_msg;
        RETURN_STATUS_SYNTAX_ERROR(err_msg);
        }

    if(pad > shape_){
        std::string err_msg ="expected  pad < input.size()";
        MS_LOG(ERROR) << err_msg;
        RETURN_STATUS_SYNTAX_ERROR(err_msg);
    }

    std::shared_ptr<Tensor> input_data_tensor;
    int n_columns;


    if (window == "Kaiser"|| window == "kaiser"){
        fft_window = window_function(window, win_length,3.0);
    }
    else fft_window = window_function(window, win_length);

    if(win_length < n_fft){
        int padding =(n_fft-win_length)/2;
        fft_window = Pad(fft_window,padding); //# 进行填充
        CHECK_FAIL_RETURN_UNEXPECTED(fft_window.size() == n_fft, "win_length is not equal with n_fft.");
    }

    if(input->Rank() == 1){
        for(int i=0;i<shape_;i++){
            input->GetItemAt(&input_data_vector[i],{i});
        }
        if(pad != 0){
            input_data_vector = Pad(input_data_vector,pad,"constant");}
        int pad_center;
        pad_center = n_fft/2;
        //进行Pad
        input_data_vector = Pad(input_data_vector,pad_center);

        Tensor::CreateFromVector(input_data_vector,TensorShape ({ (long int) input_data_vector.size()}),&input_data_tensor);
        for(int i=0;;i++){
            if((i+1)*hop_length+n_fft>input_data_vector.size()){
                n_columns=i+1;
                break;
            }
        }
        n_columns_ = n_columns;
    }//一维数据进行pad操作
    else{
    int length = shape_+pad*2+n_fft;
        Tensor::CreateEmpty(TensorShape ({input->shape()[0],(long int) length}),input->type(),&input_data_tensor);
        for(int m=0;m<input->shape()[0];m++){
             std::vector <double> input_data_vector_R2(shape_);
            for(int i=0;i<shape_;i++){
            input->GetItemAt(&input_data_vector_R2[i],{m,i});
            }
        if(pad != 0){
            input_data_vector_R2 = Pad(input_data_vector_R2,pad,"constant");}
        int pad_center;
        pad_center = n_fft/2;
        //进行Pad
        input_data_vector_R2 = Pad(input_data_vector_R2,pad_center);
        for(int i=0;i<shape_;i++){
            input_data_tensor->SetItemAt({m,i},input_data_vector_R2[i]);
            }
        }
       for(int i=0;;i++){
        if((i+1)*hop_length+n_fft>input_data_tensor->shape()[-1]){
            n_columns=i+1;
            break;
        }
    }
    n_columns_ = n_columns;
    }//二维数据转换成vector


    *output =  stft(input_data_tensor,n_fft,fft_window,win_length,hop_length,n_columns,normalized,power);  //进行分解spec_f得到的是带有实部虚部的数，将这进行分解出来

    return Status::OK();
}

    // 实现算子类的 Compute 函数  主要实现函数
    Status SpectrogramOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output){
    // 做一些参数校验（此宏已包含在 tensor_op.h）
    IO_CHECK(input, output);
    // 处理输入 Tensor，得到输出 Tensor，并检查状态码是否正常
    if(input->Rank() > 2){
            std::string err_msg ="input.rank is error,expected input.rank < 3,";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
     }
    if(input->type() != DataType::DE_FLOAT16 && input->type() != DataType::DE_FLOAT32 && input->type() != DataType::DE_FLOAT64){
            std::string err_msg ="input.type is error,expected input.type is float , double ";
            MS_LOG(ERROR) << err_msg;
            RETURN_STATUS_SYNTAX_ERROR(err_msg);
    }

    if(win_length_ == 0) win_length_ = n_fft_;

    if(hop_length_ == 0) hop_length_ = win_length_/2;

    Status rc = spectrogram(input, output,pad_,window_,n_fft_,hop_length_,win_length_,power_,normalized_);

    RETURN_IF_NOT_OK(rc);
    // 返回一个正常的状态码
    return Status::OK();
    }



    Status SpectrogramOp::OutputShape(const std::vector<TensorShape> &inputs, std::vector<TensorShape> &outputs) {
    // 根据输入 TensorShape 计算输出 TensorShape ...
      RETURN_IF_NOT_OK(TensorOp::OutputShape(inputs, outputs));
       outputs.clear();
       if(inputs.size() ==1){
           if(power_ == 0){
               TensorShape out = TensorShape{n_fft_/2+1,n_columns_,2};
                outputs.emplace_back(out);
           }
           else {
           TensorShape out = TensorShape{n_fft_/2+1,n_columns_};
           outputs.emplace_back(out);
           }
         }
//       }else{
//           if(power_ == 0){
//               TensorShape out = TensorShape{inputs[0],n_fft_/2+1,n_columns_,2};
//               outputs.emplace_back(out);
//           }
//           else {
//           TensorShape out = TensorShape{inputs[0],n_fft_/2+1,n_columns_};
//           outputs.emplace_back(out);
//           }
//       }

       if (!outputs.empty()) return Status::OK();
       return Status(StatusCode::kMDUnexpectedError, "SpectrogramOp: invalid input shape.");
    }

    // 涉及到输出数据类型的变化，如 Decode 会改变输出图像的数据类型，则需要重载此函数
    Status SpectrogramOp::OutputType(const std::vector<DataType> &inputs, std::vector<DataType> &outputs) {
    // 根据输入 DataType 计算输出 DataType ...
    return Status::OK();
    }

}  // namespace dataset
}  // namespace mindspore