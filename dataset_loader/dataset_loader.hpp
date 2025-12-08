#ifndef NEURAL_NETWORK_DATASET_LOADER_HPP
#define NEURAL_NETWORK_DATASET_LOADER_HPP

#include <vector>
#include <string>
#include <filesystem>
#include <iostream>
#include "../input_data/opencv/build/include/opencv2/opencv.hpp"

namespace fs = std::filesystem;

namespace neural_network {

inline std::vector<cv::Mat> load_dataset_from_folder(const std::string& folder_path) { // <--- ДОБАВЛЕНО 'inline'
    std::vector<cv::Mat> dataset;
    
    if (!fs::exists(folder_path) || !fs::is_directory(folder_path)) {
        std::cerr << "ERROR: path to a dataset doesnt exist " 
                  << folder_path << std::endl;
        return dataset;
    }

    std::cout << "Loading dataset from: " << folder_path << std::endl;

    for (const auto& entry : fs::directory_iterator(folder_path)) {
        
        if (entry.is_regular_file()) {
            std::string file_path = entry.path().string();
            std::string extension = entry.path().extension().string();

            if (extension == ".jpg" || extension == ".JPEG" || extension == ".png" || extension == ".bmp") {
                
                cv::Mat img = cv::imread(file_path, cv::IMREAD_GRAYSCALE);

                if (!img.empty()) {
                    dataset.push_back(img);
                } else {
                    std::cerr << "Cant load image: " << file_path << std::endl;
                }
            }
        }
    }

    std::cout << "Loaded " << dataset.size() << " images." << std::endl;
    return dataset;
}

}

#endif