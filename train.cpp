#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <algorithm>
#include <cstdio>
#include <opencv2/opencv.hpp>

#include "dyadic_rational/DyadicRational.hpp"
#include "core/GraphInterval.hpp"
#include "neural_network/Layers.hpp"
#include "neural_network/Optimizer.hpp"

namespace fs = std::filesystem;

/**
 * @brief Метод преобразования матрицы OpenCV в плоский вектор двоично-рациональных чисел.
 * Нормализует входные данные, приводя значения пикселей из диапазона [0, 255] к диапазону [0, 1).
 * @param img Входное изображение.
 * @return Вектор DyadicRational.
 */
std::vector<DyadicRational> cvMatToFlatVector(const cv::Mat& img) {
    if (img.empty() || img.type() != CV_8UC1) {
        std::cerr << "Error: Image is empty or not CV_8UC1" << std::endl;
        return {};
    }
    int rows = img.rows;
    int cols = img.cols;
    std::vector<DyadicRational> flat_vector;
    flat_vector.reserve(rows * cols);
    
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            flat_vector.emplace_back(static_cast<long long>(img.at<uchar>(i, j)), 8);
        }
    }
    return flat_vector;
}

/**
 * @brief Загрузка всех изображений из набора данных.
 * @param folder_path Путь к директории.
 * @return Вектор матриц OpenCV.
 */
std::vector<cv::Mat> load_dataset_from_folder(const std::string& folder_path) {
    std::vector<cv::Mat> images;
    if (!fs::exists(folder_path)) {
        std::cerr << "Dataset path does not exist: " << folder_path << std::endl;
        return images;
    }

    for (const auto& entry : fs::directory_iterator(folder_path)) {
        if (entry.is_regular_file()) {
            std::string path = entry.path().string();
            cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
            if (!img.empty()) {
                images.push_back(img);
            }
        }
    }
    return images;
}

int main() {
    std::remove("autoencoder_weights.bin");
    std::remove("training_history.bin");
    
    std::cout << "Started training process" << std::endl;

    std::string dataset_path = "../../dataset_loader/train_data"; 
    std::vector<cv::Mat> raw_images = load_dataset_from_folder(dataset_path);
    std::cout << "Loaded " << raw_images.size() << " images." << std::endl;

    if (raw_images.empty()) return -1;

    cv::Size training_target_size(3, 1); 
    
    std::vector<std::vector<DyadicRational>> flat_dataset;
    for (const auto& img : raw_images) {
        cv::Mat resized;
        cv::resize(img, resized, training_target_size, 0, 0, cv::INTER_AREA);
        flat_dataset.push_back(cvMatToFlatVector(resized));
    }

    std::vector<GraphInterval> all_params;
    
    // Архитектура сети (3 -> 2 -> 3)
    DenseLayer encoder(3, 2, all_params, ActivationType::LINEAR, 2); 
    DenseLayer decoder(2, 3, all_params, ActivationType::LINEAR, 2);

    SimpleOptimizer optimizer(all_params, DyadicRational(1, 9), DyadicRational(5));

    // Целевая ширина интервала (0.0625).
    DyadicRational target_width(1, 4); 
    
    // Вес Reconstruction Loss.
    DyadicRational gamma(20);  
    
    // Вес Width Loss.
    DyadicRational alpha(10);  
    
    // Вес Coverage Loss.
    DyadicRational beta(1);    
    
    // Нормировка (1 / кол-во выходов ~ 0.5)
    DyadicRational norm_scale(1, 2); 

    int epochs = 150;
    int subset_size = 200;
    std::random_device rd;
    std::mt19937 g(rd());

    for (int e = 0; e < epochs; ++e) {
        DyadicRational total_recon_loss(0);
        DyadicRational total_width_loss(0);
        DyadicRational total_cover_loss(0);
        DyadicRational total_epoch_loss(0);

        if (e == 40) optimizer.learning_rate = DyadicRational(1, 10); 
        if (e == 100) optimizer.learning_rate = DyadicRational(1, 12); 

        std::shuffle(flat_dataset.begin(), flat_dataset.end(), g);
        size_t current_batch_size = std::min((size_t)subset_size, flat_dataset.size());

        for (size_t i = 0; i < current_batch_size; ++i) {
            
            std::vector<GraphInterval> input_intervals;
            for (const auto& val : flat_dataset[i]) {
                input_intervals.push_back(GraphInterval(MultiHInterval(val, val)));
            }

            auto hidden = encoder.forward(input_intervals, true);
            
            auto output = decoder.forward(hidden, false);

            std::vector<GraphInterval> computation_losses;
            
            DyadicRational eff_gamma = gamma * norm_scale;
            DyadicRational eff_alpha = alpha * norm_scale;
            DyadicRational eff_beta  = beta * norm_scale;

            for (size_t j = 0; j < output.size(); ++j) {
                GraphInterval out = output[j];
                DyadicRational target = flat_dataset[i][j];
                size_t subs = out.get_sub_count();
                
                for (size_t k = 0; k < subs; ++k) {
                    auto [l, u] = out.get_sub_bounds(k);
                    bool is_covered = (l <= target && u >= target);

                    // 1. Recon Loss
                    auto l_recon = GraphInterval::create_component_loss(out, k, 0, target, eff_gamma);
                    computation_losses.push_back(l_recon);
                    total_recon_loss = total_recon_loss + l_recon.get_global_lower();

                    if (is_covered) {
                        // 2. Width Loss
                        auto l_width = GraphInterval::create_component_loss(out, k, 1, target_width, eff_alpha);
                        computation_losses.push_back(l_width);
                        total_width_loss = total_width_loss + l_width.get_global_lower();
                    } else {
                        // 3. Coverage Loss
                        auto l_cover = GraphInterval::create_component_loss(out, k, 2, target, eff_beta);
                        computation_losses.push_back(l_cover);
                        total_cover_loss = total_cover_loss + l_cover.get_global_lower();
                    }
                }
            }

            if (!computation_losses.empty()) {
                GraphInterval sum_loss_node = computation_losses[0];
                for (size_t k = 1; k < computation_losses.size(); ++k) {
                    sum_loss_node = GraphInterval::add(sum_loss_node, computation_losses[k]);
                }

                sum_loss_node.backward();
                optimizer.step();
                
                total_epoch_loss = total_epoch_loss + sum_loss_node.get_global_lower();
            }
            
            ComputationGraph::get().clear_intermediate();
        }

        if ((e + 1) % 5 == 0 || e == 0) {
            double div = (double)current_batch_size;
            double avg_recon = total_recon_loss.to_double_approx() / div;
            double avg_width = total_width_loss.to_double_approx() / div;
            double avg_cover = total_cover_loss.to_double_approx() / div;
            double avg_total_loss = total_epoch_loss.to_double_approx() / div;

            std::cout << "Epoch " << e + 1 << "/" << epochs
                      << ", Average Reconstruction Loss: " << avg_recon << " | "
                      << "Average Width Loss: " << avg_width << " | "
                      << "Average Coverage Loss: " << avg_cover << " | "
                      << "Average Total Loss: " << avg_total_loss 
                      << std::endl;
        }
    }

    std::ofstream fout("autoencoder_weights.bin", std::ios::binary);
    encoder.save(fout);
    decoder.save(fout);
    fout.close();
    std::cout << "Weights saved." << std::endl;

    return 0;
}