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
#include "input_data/get_input_data.hpp"

#include <opencv2/opencv.hpp>

std::vector<DiffIntervalPtr> AutoGradGraph::graph;
BackwardGraph* AutoGradGraph::active_backward_graph = nullptr;
TimeStamp AutoGradGraph::active_time = 0;

std::vector<DyadicRational> cvMatToFlatVector(const cv::Mat& img) {
    if (img.empty() || img.type() != CV_8UC1) {
        std::cerr << "Error" << std::endl;
        return {};
    }
    int rows = img.rows;
    int cols = img.cols;
    std::vector<DyadicRational> flat_vector(rows * cols);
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
    std::cout << "--- TRAINING (3 -> 2 -> 3) ---" << std::endl;
    
    std::string dataset_path = "../../dataset_loader/train_data"; 
    std::vector<cv::Mat> image_dataset_mat = neural_network::load_dataset_from_folder(dataset_path);
    
    int input_dim = 3;
    int hidden_dim = 2;
    cv::Size training_target_size(3, 1); 
    
    std::vector<std::vector<DyadicRational>> flat_dataset; 
    for (const auto& img : image_dataset_mat) {
        cv::Mat resized_img;
        cv::resize(img, resized_img, training_target_size, 0, 0, cv::INTER_AREA);
        flat_dataset.push_back(cvMatToFlatVector(resized_img));
    }
    std::cout << "Dataset size: " << flat_dataset.size() << std::endl;

    BackwardGraph bg;
    AutoGradGraph::set_context(bg, 0);

    DiffAutoencoder ae(input_dim, hidden_dim, bg);

    NodeID weights_id_limit = AutoGradGraph::get_next_id();
    
    //double lr = 0.001;
    double lr = 0.01;
    SimpleOptimizer optimizer(ae.parameters, bg, lr, 1.0);

    int epochs = 150;
    int subset_size = 500; 
    std::random_device rd;
    std::mt19937 g(rd());

    if (std::filesystem::exists("autoencoder_weights.bin")) {
        std::filesystem::remove("autoencoder_weights.bin");
    }

    TimeStamp global_time = 0;

    for (int e = 0; e < epochs; ++e) {
        DyadicRational accumulated_loss(0);
        DyadicRational accumulated_recon_loss(0);
        DyadicRational accumulated_width_loss(0);
        DyadicRational accumulated_cover_loss(0);

        int img_count = 0;

        if (e == 20) optimizer.learning_rate = 0.001;
        if (e == 60) optimizer.learning_rate = 0.0001;
        
        std::shuffle(flat_dataset.begin(), flat_dataset.end(), g);
        std::vector<std::vector<DyadicRational>> mini_dataset;
        if (flat_dataset.size() > subset_size) mini_dataset.assign(flat_dataset.begin(), flat_dataset.begin() + subset_size);
        else mini_dataset = flat_dataset;

        for (const auto& image_vector : mini_dataset) {
            AutoGradGraph::reset_id_counter(weights_id_limit);

            AutoGradGraph::clear_graph();
            AutoGradGraph::set_context(bg, global_time);
            
            std::vector<DiffIntervalPtr> input_intervals;
            for (const DyadicRational& val : image_vector) {
                input_intervals.push_back(std::make_shared<DiffInterval>(val, val));
            }
            
            auto output_intervals = ae.forward(input_intervals).final_output;

            std::vector<DiffIntervalPtr> all_loss_components;
            
            DyadicRational target_width(1, 4); // Цель ~ 0.0625
            DyadicRational alpha(10);    // Width Weight (0.5)
            DyadicRational gamma(20);       // Recon Weight (10)
            DyadicRational beta(1);      // Coverage Weight (20)

            for (size_t i = 0; i < output_intervals.size(); ++i) {
                const auto& out = output_intervals[i];
                const auto& target = input_intervals[i]; 

                DyadicRational target_val = target->get_global_lower();

                for (size_t k = 0; k < out->sub_intervals.size(); ++k) {
                    const auto& sub = out->sub_intervals[k];
                    
                    auto [sub_l, sub_u] = bg.get_value(sub.loc.id, global_time);

                    DyadicRational zero(0);
                    DyadicRational lower_viol = (sub_l > target_val) ? (sub_l - target_val) : zero;
                    DyadicRational upper_viol = (sub_u < target_val) ? (target_val - sub_u) : zero;
                    
                    bool is_covered = (lower_viol == zero) && (upper_viol == zero);

                    // КОМПОНЕНТ 1: RECON LOSS
                    DyadicRational mid_val = (sub_l + sub_u) * DyadicRational(1, 1); // * 0.5
                    DyadicRational mid_err = mid_val - target_val; 
                    DyadicRational r_loss_val = mid_err * mid_err;

                    accumulated_recon_loss = accumulated_recon_loss + (r_loss_val * gamma);

                    auto r_node = std::make_shared<DiffInterval>(r_loss_val, r_loss_val);
                    DiffIntervalWeakPtr r_weak = r_node;
                    
                    r_node->_backward = [out, k, r_weak, mid_err](BackwardGraph& bg_ref, TimeStamp t) {
                        if (auto node = r_weak.lock()) {
                            NodeID loss_id = node->sub_intervals[0].loc.id;
                            auto [gl, gu] = bg_ref.get_gradient(loss_id, t);
                            
                            if (gl == DyadicRational(0)) return;

                            if (k < out->sub_intervals.size()) {
                                NodeID target_id = out->sub_intervals[k].loc.id;
                                DyadicRational update = gl * mid_err;
                                bg_ref.add_gradient(target_id, t, update, update);
                            }
                        }
                    };
                    AutoGradGraph::graph.push_back(r_node);
                    all_loss_components.push_back(r_node * gamma);

                    if (is_covered) {
                        // КОМПОНЕНТ 2: WIDTH LOSS
                        DyadicRational width_val = sub_u - sub_l;
                        DyadicRational width_err = width_val - target_width;
                        DyadicRational w_loss_val = width_err * width_err;

                        accumulated_width_loss = accumulated_width_loss + (w_loss_val * alpha);

                        auto w_node = std::make_shared<DiffInterval>(w_loss_val, w_loss_val);
                        DiffIntervalWeakPtr w_weak = w_node;
                        
                        w_node->_backward = [out, k, w_weak, width_err](BackwardGraph& bg_ref, TimeStamp t) {
                            if (auto node = w_weak.lock()) {
                                NodeID loss_id = node->sub_intervals[0].loc.id;
                                auto [gl, gu] = bg_ref.get_gradient(loss_id, t);
                                
                                if (gl == DyadicRational(0)) return;

                                DyadicRational two(2);
                                DyadicRational minus_two(-2);
                                
                                if (k < out->sub_intervals.size()) {
                                    NodeID target_id = out->sub_intervals[k].loc.id;
                                    bg_ref.add_gradient(target_id, t, 
                                        gl * (minus_two * width_err),
                                        gl * (two * width_err)
                                    );
                                }
                            }
                        };
                        AutoGradGraph::graph.push_back(w_node);
                        all_loss_components.push_back(w_node * alpha);
                    } 
                    else {
                        // КОМПОНЕНТ 3: COVERAGE LOSS
                        DyadicRational c_loss_val = (lower_viol * lower_viol) + (upper_viol * upper_viol);
                        
                        if (c_loss_val.k != Bignum(0)) {
                            accumulated_cover_loss = accumulated_cover_loss + (c_loss_val * beta);
                            auto c_node = std::make_shared<DiffInterval>(c_loss_val, c_loss_val);
                            DiffIntervalWeakPtr c_weak = c_node;
                            
                            c_node->_backward = [out, k, c_weak, lower_viol, upper_viol](BackwardGraph& bg_ref, TimeStamp t) {
                                if (auto node = c_weak.lock()) {
                                    NodeID loss_id = node->sub_intervals[0].loc.id;
                                    auto [gl, gu] = bg_ref.get_gradient(loss_id, t);
                                    
                                    if (gl == DyadicRational(0)) return;

                                    DyadicRational two(2);
                                    DyadicRational minus_two(-2);
                                    
                                    if (k < out->sub_intervals.size()) {
                                        NodeID target_id = out->sub_intervals[k].loc.id;
                                        DyadicRational update_l(0);
                                        DyadicRational update_u(0);

                                        if (lower_viol.k != Bignum(0))
                                            update_l = gl * (two * lower_viol);
                                        
                                        if (upper_viol.k != Bignum(0))
                                            update_u = gl * (minus_two * upper_viol);
                                        
                                        bg_ref.add_gradient(target_id, t, update_l, update_u);
                                    }
                                }
                            };
                            AutoGradGraph::graph.push_back(c_node);
                            all_loss_components.push_back(c_node * beta);
                        }
                    }
                }
            }
            
            DiffIntervalPtr total_loss = sum(all_loss_components);
            total_loss->backward(bg, global_time);
            
            optimizer.step(global_time);
            
            accumulated_loss = accumulated_loss + total_loss->get_global_lower();
            img_count++;

            if (global_time > 5) {
                bg.prune_graph(global_time - 5);
            }

            global_time++;
        } 

        double avg_total_loss = accumulated_loss.to_double_approx() / (double)img_count;
        double avg_recon = accumulated_recon_loss.to_double_approx() / (double)img_count;
        double avg_width = accumulated_width_loss.to_double_approx() / (double)img_count;
        double avg_cover = accumulated_cover_loss.to_double_approx() / (double)img_count;

        if ((e + 1) % 5 == 0 || e == 0) {
            std::cout << "Epoch " << e + 1 << "/" << epochs
                      << ", Average Reconstruction Loss: " << avg_recon << " | "
                      << "Average Width Loss: " << avg_width << " | "
                      << "Average Coverage Loss: " << avg_cover << " | "
                      << "Average Total Loss: " << avg_total_loss 
                      << std::endl;
        }
    } 
    
    ae.save_weights("autoencoder_weights.bin", bg, global_time);
    std::cout << "Training complete." << std::endl;
    return 0;
}