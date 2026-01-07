#pragma once
#include "../core/GraphInterval.hpp"
#include <vector>
#include <random>
#include <fstream>

enum class ActivationType { LINEAR, RELU, SIGMOID, TANH, ARCTAN };

/**
 * @brief Класс, отвечающий за полносвязный слой. Он хранит:
 * 
 * - Размеры входа и выхода.
 * 
 * - Матрицу весов.
 * 
 * - Вектор смещений.
 * 
 * - Тип функции активации.
 * 
 * - Фактор расщепления (на сколько равных частей делит интервалы f-переход).
 * 
 * - Локальный список параметров (для сохранения в файл/загрузки из файла).
 */
class DenseLayer {
public:
    int in_size, out_size;
    std::vector<std::vector<GraphInterval>> weights;
    std::vector<GraphInterval> biases;
    ActivationType activation;
    int split_factor; 
    
    std::vector<GraphInterval> params; 
    std::vector<GraphInterval> optim_params;

    /**
     * @brief Конструктор слоя.
     * Инициализирует веса случайными маленькими числами.
     * 
     * Формула инициализации:
     * W = Random(-80, 80) * (1 / 1024)
     * 
     * Она даёт случайные числа в диапазоне примерно [-0.078, 0.078].
     * 
     * Ширина начального интервала фиксирована и равна 1/2^14 или 1/16384.
     * 
     * @param in Количество входов.
     * @param out Количество выходов.
     * @param act Тип функции активации.
     * @param split Кожффициент расщепления.
     */
    DenseLayer(int in, int out, std::vector<GraphInterval>& out_params_ref, ActivationType act, int split = 1)
        : in_size(in), out_size(out), activation(act), split_factor(split) 
    {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis(-80, 80);

        weights.resize(in);
        for(int i=0; i<in; ++i) {
            for(int j=0; j<out; ++j) {
                long long r_val = dis(gen);
                DyadicRational center(r_val, 10); 
                DyadicRational epsilon(1, 14); 
                
                GraphInterval w(MultiHInterval(center - epsilon, center + epsilon), true);
                weights[i].push_back(w);
                
                params.push_back(w);
                out_params_ref.push_back(w);
            }
        }
        
        for(int j=0; j<out; ++j) {
            GraphInterval b(MultiHInterval(DyadicRational(0), DyadicRational(0)), true);
            biases.push_back(b);
            
            params.push_back(b);
            out_params_ref.push_back(b);
        }
    }

    /**
     * @brief Прямой проход.
     * @param input Входной вектор интервалов.
     * @param flatten_output Флаг стратегии слияния.
     * 
     * - `true` (для скрытого слоя). Слияние касающихся и пересекающихся интервалов.
     * 
     * - `false` (для выходного слоя). Слияние только перекрывающихся интервалов.
     * 
     * @return Вектор выходных интервалов.
     */
    std::vector<GraphInterval> forward(const std::vector<GraphInterval>& input, bool flatten_output) {
        std::vector<GraphInterval> output;
        
        std::vector<GraphInterval> split_input;
        if (split_factor > 1) {
            for(auto in : input) split_input.push_back(in.fission(split_factor));
        } else {
            split_input = input;
        }

        for(int j=0; j<out_size; ++j) {
            GraphInterval sum_acc = biases[j];
            
            for(int i=0; i<in_size; ++i) {
                GraphInterval w_used = weights[i][j];
                if (split_factor > 1) w_used = w_used.fission(split_factor);
                
                GraphInterval prod = split_input[i] * w_used;
                
                sum_acc = GraphInterval::add(sum_acc, prod);
                
                sum_acc = GraphInterval::fusion(sum_acc, true); 
            }
            
            if (flatten_output) {
                sum_acc = GraphInterval::fusion(sum_acc, false); 
            } else {
                sum_acc = GraphInterval::fusion(sum_acc, true); 
            }
            output.push_back(sum_acc);
        }
        return output;
    }
    
    /**
     * @brief Сохранение весов нейронов слоя в файл.
     */
    void save(std::ofstream& out) {
        auto& cg = ComputationGraph::get();
        for(auto& p : params) {
            cg.get_node(p.id).value.serialize(out);
        }
    }
};