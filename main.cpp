#include <iostream>
#include <vector>
#include <variant>
#include <filesystem>
#include <cmath> 
#include <random>
#include <algorithm>

#include "DiffInterval.hpp" 
#include "graph/BackwardGraph.hpp"
#include "network/network.hpp" 
#include "dataset_loader/dataset_loader.hpp"

#include <opencv2/opencv.hpp>

std::vector<DiffIntervalPtr> AutoGradGraph::graph;
BackwardGraph* AutoGradGraph::active_backward_graph = nullptr;
TimeStamp AutoGradGraph::active_time = 0;

std::vector<DyadicRational> cvMatToFlatVector(const cv::Mat& img) {
    if (img.empty() || img.type() != CV_8UC1) {
        std::cerr << "Error: Image is empty or not 8-bit grayscale." << std::endl;
        return {};
    }
    int rows = img.rows;
    int cols = img.cols;
    int size = rows * cols;
    std::vector<DyadicRational> flat_vector(size); 
    int k = 0;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            flat_vector[k] = DyadicRational(img.at<uchar>(i, j), 8); 
            k++;
        }
    }
    return flat_vector;
}


int main() {
    // --- 1. SETUP ---
    std::cout << "Current Working Directory: " << std::filesystem::current_path() << std::endl;
    
    int target_width = 3;
    int target_height = 1;
    cv::Size training_target_size(target_width, target_height);
    int input_dim = target_width * target_height;
    int hidden_dim = 2;
    
    std::cout << "Prediction script starting..." << std::endl;
    std::cout << "Network architecture: " << input_dim << " -> " << hidden_dim << " -> " << input_dim << std::endl;

    // --- 2. DATA LOADING ---
    std::string dataset_path = "../../dataset_loader/train_data"; 
    std::vector<cv::Mat> image_dataset_mat = neural_network::load_dataset_from_folder(dataset_path);
    if (image_dataset_mat.empty()) {
        std::cerr << "Failed to load dataset. Check path: " << dataset_path << std::endl;
        return -1;
    }

    std::cout << "Resizing all dataset images to " << target_width << "x" << target_height << "..." << std::endl;
    std::vector<std::vector<DyadicRational>> flat_dataset;
    for (const auto& img : image_dataset_mat) {
        cv::Mat resized_img;
        cv::resize(img, resized_img, training_target_size, 0, 0, cv::INTER_AREA);
        flat_dataset.push_back(cvMatToFlatVector(resized_img));
    }
    std::cout << "Dataset loaded: " << flat_dataset.size() << " vectors." << std::endl;


    // --- 3. NETWORK SETUP & WEIGHT LOADING ---

    BackwardGraph bg;
    TimeStamp inference_time = 0;
    AutoGradGraph::set_context(bg, inference_time);

    DiffAutoencoder ae(input_dim, hidden_dim, bg);
    if (std::filesystem::exists("autoencoder_weights.bin")) {
        ae.load_weights("autoencoder_weights.bin", bg, inference_time);
        std::cout << "Pre-trained weights loaded." << std::endl;
    } else {
        std::cerr << "Warning: weights file not found! Using random weights." << std::endl;
    }

    // --- 4. TESTING (Inference) ---
    std::cout << "\n--- Testing on FIRST training image [0] ---" << std::endl;
    cv::Size testing_target_size(target_width, target_height); 
    
    std::vector<DyadicRational> flat_test_img = flat_dataset[0];
    
    cv::Mat resized_test_img(target_height, target_width, CV_8UC1);
    int k_in = 0;
    for (int i = 0; i < resized_test_img.rows; ++i) {
        for (int j = 0; j < resized_test_img.cols; ++j) {
            double pixel_val = flat_test_img[k_in].to_double_approx() * 256.0; 
            pixel_val = std::max(0.0, std::min(255.0, pixel_val));
            resized_test_img.at<uchar>(i, j) = static_cast<uchar>(pixel_val);
            k_in++;
        }
    }
    std::string input_filename = "input_image_resized.jpg";
    cv::imwrite(input_filename, resized_test_img);
    std::cout << "Success! Input image (Training[0]) saved to: " << input_filename << std::endl;

    AutoGradGraph::clear_graph(); 
    AutoGradGraph::set_context(bg, inference_time);
    
    std::vector<DiffIntervalPtr> test_input_intervals;
    for (const DyadicRational& val : flat_test_img) {
        test_input_intervals.push_back(std::make_shared<DiffInterval>(val, val));
    }
    
    DiffAutoencoder::AE_Output test_ae_out = ae.forward(test_input_intervals);
    std::vector<DiffIntervalPtr> test_bottleneck_out = test_ae_out.bottleneck;
    std::vector<DiffIntervalPtr> test_output_intervals = test_ae_out.final_output;

    cv::Mat output_image(testing_target_size, CV_8UC1);
    int k = 0; 
    for (int i = 0; i < output_image.rows; ++i) {
        for (int j = 0; j < output_image.cols; ++j) {
            const auto& out_interval = test_output_intervals[k];
            
            DyadicRational out_l = out_interval->get_global_lower();
            DyadicRational out_u = out_interval->get_global_upper();
            DyadicRational midpoint = (out_l + out_u) * DyadicRational(1, 1);

            double pixel_val = midpoint.to_double_approx() * 256.0; 
            pixel_val = std::max(0.0, std::min(255.0, pixel_val)); 
            output_image.at<uchar>(i, j) = static_cast<uchar>(pixel_val);
            k++;
        }
    }
    std::string output_filename = "output_image_test.jpg";
    cv::imwrite(output_filename, output_image);
    std::cout << "Success! Output image saved to: " << output_filename << std::endl;
    
    cv::Mat bottleneck_image(1, 2, CV_8UC1); 
    k = 0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 1; ++j) {
            const auto& out_interval = test_bottleneck_out[k];
            
            DyadicRational out_l = out_interval->get_global_lower();
            DyadicRational out_u = out_interval->get_global_upper();
            DyadicRational midpoint = (out_l + out_u) * DyadicRational(1, 1);
            
            double midpoint_double = midpoint.to_double_approx(); 
            double norm_val = (std::tanh(midpoint_double) + 1.0) / 2.0;
            double pixel_val = norm_val * 255.0; 
            pixel_val = std::max(0.0, std::min(255.0, pixel_val)); 
            bottleneck_image.at<uchar>(i, j) = static_cast<uchar>(pixel_val);
            k++;
        }
    }
    std::string bottleneck_filename = "bottleneck_image.jpg";
    cv::imwrite(bottleneck_filename, bottleneck_image);
    std::cout << "Success! Bottleneck image (Layer 2) saved to: " << bottleneck_filename << std::endl;

    std::cout << "\nInput | Output Interval (DyadicRational Format)" << std::endl; 
    std::cout << "-----------------------------------------------" << std::endl;
    
    for (int i = 0; i < 3; ++i) { 
        DyadicRational out_l = test_output_intervals[i]->get_global_lower();
        DyadicRational out_u = test_output_intervals[i]->get_global_upper();
        
        DyadicRational midpoint = (out_l + out_u) * DyadicRational(1, 1); 

        std::cout << flat_test_img[i] 
                  << " | [" << out_l 
                  << ", " << out_u << "]" 
                  << " (Mid-exact: " << midpoint << ")"
                  << std::endl;
    }

    return 0;
}