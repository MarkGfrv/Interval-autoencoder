#pragma once
#include "DiffInterval.hpp" 
#include "../dyadic_rational/DyadicRational.hpp" 
#include <random>
#include <vector>
#include <cmath>
#include <fstream>
#include <algorithm> 

/**
 * ReLU (Rectified Linear Unit): f(x) = max(0, x)
 */
inline DiffIntervalPtr relu(DiffIntervalPtr a) {
    DyadicRational zero(0);
    DyadicRational new_l = std::max(zero, a->get_global_lower());
    DyadicRational new_u = std::max(zero, a->get_global_upper());
    
    auto out = std::make_shared<DiffInterval>(new_l, new_u);
    
    DiffIntervalWeakPtr out_weak = out;
    out->_backward = [a, out_weak, new_l, new_u](BackwardGraph& bg, TimeStamp t) {
        if (auto out_node = out_weak.lock()) {
            NodeID out_id = out_node->sub_intervals[0].loc.id;
            auto [gl, gu] = bg.get_gradient(out_id, t);
            
            if (gl == DyadicRational(0) && gu == DyadicRational(0)) return;

            DyadicRational pass_grad_l = (new_l > DyadicRational(0)) ? gl : DyadicRational(0);
            DyadicRational pass_grad_u = (new_u > DyadicRational(0)) ? gu : DyadicRational(0);

            for (const auto& sub_a : a->sub_intervals) {
                bg.add_gradient(sub_a.loc.id, t, pass_grad_l, pass_grad_u);
            }
        }
    };
    AutoGradGraph::graph.push_back(out);
    return out;
}

/**
 * Leaky ReLU: f(x) = x (если x > 0) иначе alpha * x
 */
inline DiffIntervalPtr leaky_relu(DiffIntervalPtr a) {
    DyadicRational alpha(1, 7);
    DiffIntervalPtr a_leaky = a * alpha; 
    
    DyadicRational new_l = std::max(a_leaky->get_global_lower(), a->get_global_lower());
    DyadicRational new_u = std::max(a_leaky->get_global_upper(), a->get_global_upper());
    
    auto out = std::make_shared<DiffInterval>(new_l, new_u);
    
    DiffIntervalWeakPtr out_weak = out;
    out->_backward = [a, out_weak, alpha](BackwardGraph& bg, TimeStamp t) {
        if (auto out_node = out_weak.lock()) {
            NodeID out_id = out_node->sub_intervals[0].loc.id;
            auto [gl, gu] = bg.get_gradient(out_id, t);

            if (gl == DyadicRational(0) && gu == DyadicRational(0)) return;

            DyadicRational a_val = AutoGradGraph::get_val(a->sub_intervals[0].loc.id).first;

            DyadicRational mult_l = (a_val >= DyadicRational(0)) ? DyadicRational(1) : alpha;
            DyadicRational mult_u = mult_l;

            DyadicRational prop_l = gl * mult_l;
            DyadicRational prop_u = gu * mult_u;

            for (const auto& sub_a : a->sub_intervals) {
                bg.add_gradient(sub_a.loc.id, t, prop_l, prop_u);
            }
        }
    };
    AutoGradGraph::graph.push_back(out);
    return out;
}

// Оптимизатор
// Реализует прямую коррекцию границ: W = W - lr * grad
class SimpleOptimizer {
public:
    std::vector<DiffIntervalPtr>& params;
    BackwardGraph& bg;
    double learning_rate;
    double max_grad_norm;

    SimpleOptimizer(std::vector<DiffIntervalPtr>& parameters, BackwardGraph& graph, double lr = 0.001, double max_norm = 10.0) 
        : params(parameters), bg(graph), learning_rate(lr), max_grad_norm(max_norm)
    {}
    
    /**
     * Один шаг оптимизатора.
     * @param t Текущий момент времени.
     */
    void step(TimeStamp t) {
        double total_norm_sq = 0.0;

        for (const auto& param : params) {
            for (const auto& sub : param->sub_intervals) {
                auto [gl, gu] = bg.get_gradient(sub.loc.id, t);
                double d_gl = gl.to_double_approx();
                double d_gu = gu.to_double_approx();
                total_norm_sq += d_gl * d_gl + d_gu * d_gu;
            }
        }

        double total_norm = std::sqrt(total_norm_sq);
        double clip_coeff = (total_norm > max_grad_norm) ? (max_grad_norm / total_norm) : 1.0;

        for (auto& param : params) {
            for (const auto& sub : param->sub_intervals) {
                NodeID id = sub.loc.id;
                
                auto [l, u] = bg.get_value(id, t);
                auto [gl, gu] = bg.get_gradient(id, t);

                double d_l = l.to_double_approx();
                double d_u = u.to_double_approx();
                double d_gl = gl.to_double_approx() * clip_coeff;
                double d_gu = gu.to_double_approx() * clip_coeff;

                double new_l_d = d_l - (learning_rate * d_gl);
                double new_u_d = d_u - (learning_rate * d_gu);

                if (new_l_d > new_u_d) {
                    double mid = (new_l_d + new_u_d) / 2.0;
                    new_l_d = mid - 1e-8;
                    new_u_d = mid + 1e-8;
                }

                bg.set_value(id, t + 1, DyadicRational(new_l_d), DyadicRational(new_u_d));
            }
        }
    }
};

enum class ActivationType { RELU, LEAKY_RELU, LINEAR };

/**
 * Один слой нейронной сети.
 * Представляет собой полносвязный (Dense) слой по умолчанию.
 */
class DiffIntervalLayer {
public:
    std::vector<std::vector<DiffIntervalPtr>> weights;
    std::vector<DiffIntervalPtr> biases;
    int input_size;
    int output_size;
    ActivationType activation; 
    
    int f_split_factor; 
    bool split_input;

    DiffIntervalLayer(int in_size, int out_size, 
                        std::vector<DiffIntervalPtr>& all_params,
                        BackwardGraph& bg,
                        ActivationType act,
                        int split = 1, bool _split_input = true) 
        : input_size(in_size), output_size(out_size), activation(act),
          f_split_factor(split), split_input(_split_input)
    {
        std::random_device rd;
        std::mt19937 gen(rd());

        // Инициализация весов методом Xavier.
        double limit = std::sqrt(6.0 / (input_size + output_size)) * 0.5; 
        std::uniform_real_distribution<> dis_center(-limit, limit);

        double radius = 0.01;
        //double radius = 0.2;

        weights.resize(input_size);
        for (int i = 0; i < input_size; ++i) {
            weights[i].resize(output_size);
            for (int j = 0; j < output_size; ++j) {
                double center = dis_center(gen);
                weights[i][j] = std::make_shared<DiffInterval>(
                    DyadicRational(center - radius), 
                    DyadicRational(center + radius)
                );
                all_params.push_back(weights[i][j]); 
            }
        }
        biases.resize(output_size);
        for (int j = 0; j < output_size; ++j) {
            biases[j] = std::make_shared<DiffInterval>(
                // DyadicRational(0.001), DyadicRational(0.002)
                DyadicRational(-0.01),
                DyadicRational(0.01)
            );
            all_params.push_back(biases[j]);
        }
    }

    /**
     * Прямой проход.
     */
    std::vector<DiffIntervalPtr> forward(const std::vector<DiffIntervalPtr>& input) {
        std::vector<DiffIntervalPtr> output(output_size);
        
        for (int j = 0; j < output_size; ++j) {
            DiffIntervalPtr sum_acc = biases[j]; 
            
            for (int i = 0; i < input_size; ++i) {
                auto input_split = std::make_shared<DiffInterval>(*input[i]);
                
                {
                    std::vector<SubInterval> new_subs;
                    for(auto& sub : input_split->sub_intervals) {
                        auto [l, u] = AutoGradGraph::get_val(sub.loc.id);
                        NodeID new_id = GLOBAL_LOC_ID.fetch_add(1, std::memory_order_relaxed);
                        if (AutoGradGraph::active_backward_graph) {
                             AutoGradGraph::active_backward_graph->set_value(new_id, AutoGradGraph::active_time, l, u);
                        }
                        SubInterval new_sub(new_id, sub.lb, sub.ub);
                        new_sub.loc.id = new_id;
                        new_subs.push_back(new_sub);
                    }
                    input_split->sub_intervals = new_subs;
                }

                if (split_input && f_split_factor > 1) {
                    input_split->f_transition_up(f_split_factor);
                }

                DiffIntervalPtr original_input = input[i];
                DiffIntervalWeakPtr split_weak = input_split;

                input_split->_backward = [original_input, split_weak](BackwardGraph& bg, TimeStamp t) {
                    if (auto ws = split_weak.lock()) {
                        for (const auto& sub_split : ws->sub_intervals) {
                            auto [gl, gu] = bg.get_gradient(sub_split.loc.id, t);
                            if (gl == DyadicRational(0)) continue;

                            for (auto& sub_origin : original_input->sub_intervals) {
                                bg.add_gradient(sub_origin.loc.id, t, gl, gu);
                            }
                        }
                    }
                };
                AutoGradGraph::graph.push_back(input_split);

                auto weight_split = std::make_shared<DiffInterval>(*weights[i][j]);
                {
                    std::vector<SubInterval> new_subs;
                    for(auto& sub : weight_split->sub_intervals) {
                        auto [l, u] = AutoGradGraph::get_val(sub.loc.id);
                        NodeID new_id = GLOBAL_LOC_ID.fetch_add(1, std::memory_order_relaxed);
                        if (AutoGradGraph::active_backward_graph) {
                             AutoGradGraph::active_backward_graph->set_value(new_id, AutoGradGraph::active_time, l, u);
                        }
                        SubInterval new_sub(new_id, sub.lb, sub.ub);
                        new_sub.loc.id = new_id;
                        new_subs.push_back(new_sub);
                    }
                    weight_split->sub_intervals = new_subs;
                }

                if (f_split_factor > 1) weight_split->f_transition_up(f_split_factor);

                DiffIntervalPtr original_weight = weights[i][j];
                DiffIntervalWeakPtr w_split_weak = weight_split;

                weight_split->_backward = [original_weight, w_split_weak](BackwardGraph& bg, TimeStamp t) {
                    if (auto ws = w_split_weak.lock()) {
                        for (const auto& sub_split : ws->sub_intervals) {
                            auto [gl, gu] = bg.get_gradient(sub_split.loc.id, t);
                            if (gl == DyadicRational(0)) continue;
                            for (auto& sub_origin : original_weight->sub_intervals) {
                                bg.add_gradient(sub_origin.loc.id, t, gl, gu);
                            }
                        }
                    }
                };
                AutoGradGraph::graph.push_back(weight_split);

                auto product = input_split * weight_split;
                auto product_merged = merge_intervals(product, true);
                sum_acc = sum_acc + product_merged;
                sum_acc = merge_intervals(sum_acc, true);
            }

            if (activation == ActivationType::RELU) output[j] = relu(sum_acc);
            else if (activation == ActivationType::LEAKY_RELU) output[j] = leaky_relu(sum_acc);
            else output[j] = sum_acc;
        }
        return output;
    }

    // Сохранение весов (в файл).
    void save_weights(std::ofstream& fout, BackwardGraph& bg, TimeStamp t) {
        for (auto& row : weights) {
            for (auto& w : row) w->serialize(fout, bg, t);
        }
        for (auto& b : biases) b->serialize(fout, bg, t);
    }
    
    // Подгрузка весов (из файла).
    void load_weights(std::ifstream& fin, BackwardGraph& bg, TimeStamp t) {
        for (auto& row : weights) {
            for (auto& w : row) w->deserialize(fin, bg, t);
        }
        for (auto& b : biases) b->deserialize(fin, bg, t);
    }
};

/**
 * Класс, представляющий трёхслойный автоэнкодер.
 * Функции активации скрытого и выходного слоя - линейные.
 */
class DiffAutoencoder {
public:
    std::vector<DiffIntervalPtr> parameters; 
    DiffIntervalLayer encoder;
    DiffIntervalLayer decoder;
    
    DiffAutoencoder(int input_dim, int hidden_dim, BackwardGraph& bg)
        : encoder(input_dim, hidden_dim, parameters, bg, ActivationType::LINEAR, 2, true), 
          decoder(hidden_dim, input_dim, parameters, bg, ActivationType::LINEAR, 2, false) 
    {
        std::cout << "Autoencoder created." << std::endl;
        std::cout << "Architecture: " << input_dim << " -> " << hidden_dim << " -> " << input_dim << std::endl;
        std::cout << "Config: Encoder(Split=2), Decoder(Split=2)" << std::endl;
    }
    
    struct AE_Output {
        std::vector<DiffIntervalPtr> bottleneck; 
        std::vector<DiffIntervalPtr> final_output; 
    };

    AE_Output forward(const std::vector<DiffIntervalPtr>& input) {
        auto bottleneck_raw = encoder.forward(input);
        for (auto& bn : bottleneck_raw) {
            bn = merge_intervals(bn, false);
        }
        auto final_out = decoder.forward(bottleneck_raw);
        return {bottleneck_raw, final_out};
    }

    void save_weights(const std::string& filename, BackwardGraph& bg, TimeStamp t) {
        std::ofstream fout(filename, std::ios::binary);
        if (!fout) return;
        encoder.save_weights(fout, bg, t);
        decoder.save_weights(fout, bg, t);
        fout.close();
    }

    void load_weights(const std::string& filename, BackwardGraph& bg, TimeStamp t) {
        std::ifstream fin(filename, std::ios::binary);
        if (!fin) return;
        encoder.load_weights(fin, bg, t);
        decoder.load_weights(fin, bg, t);
        fin.close();
    }
};