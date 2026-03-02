#pragma once
#include "../core/GraphInterval.hpp"

/**
 * @brief Класс, отвечающий за оптимизатор (коррекцию параметров сети). Хранит:
 * 
 * - Список ID параметров, которые нужно обновлять.
 * 
 * - Коэффициент обучения.
 * 
 * - Максимальную норму градиентов для клиппинга.
 */
class SimpleOptimizer {
public:
    std::vector<GraphInterval> params;
    DyadicRational learning_rate;
    DyadicRational max_grad_norm;

    SimpleOptimizer(const std::vector<GraphInterval>& p, DyadicRational lr, DyadicRational max_norm) 
        : params(p), learning_rate(lr), max_grad_norm(max_norm) {}

    /**
     * @brief Выполняет один шаг градиентного спуска.
     * 
     * 1. Считает L1-норму всех градиентов параметров.
     * 
     * 2. Вычисляет коэффициент масштабирования/клиппинга, если норма превышает пороговое значение.
     * 
     * 3. Обновляет значения интервалов.
     * 
     * 4. Применяет ограничения на минимальную ширину, чтобы интервалы не схлопывались.
     */
    void step() {
        auto& cg = ComputationGraph::get();
        DyadicRational total_norm(0);

        for (const auto& param : params) {
            Node& node = cg.get_node(param.id);
            if (node.grad.sub_intervals.empty()) continue;
            total_norm = total_norm + node.grad.global_min().abs() + node.grad.global_max().abs();
        }

        DyadicRational clip_coeff(1); 
        if (total_norm > max_grad_norm) {
            clip_coeff = max_grad_norm.division(total_norm, 32);
        }
        
        for (auto& param : params) {
            Node& node = cg.get_node(param.id);
            if (node.grad.sub_intervals.empty()) continue;

            DyadicRational delta_l = node.grad.global_min() * clip_coeff * learning_rate;
            DyadicRational delta_u = node.grad.global_max() * clip_coeff * learning_rate;

            std::vector<HeteroInterval> new_subs;
            new_subs.reserve(node.value.sub_intervals.size());

            for (const auto& w_sub : node.value.sub_intervals) {
                DyadicRational new_l = w_sub.l - delta_l;
                DyadicRational new_u = w_sub.u - delta_u;
                
                if (new_l >= new_u) { 
                    DyadicRational mid = (new_l + new_u) * DyadicRational(1, 1);
                    DyadicRational min_width(1, 10); 
                    new_l = mid - min_width; 
                    new_u = mid + min_width;
                }
                
                new_l.limit_precision(64); 
                new_u.limit_precision(64);
                new_subs.emplace_back(new_l, new_u, w_sub.lb, w_sub.ub);
            }
            node.value.sub_intervals = new_subs;
        }
    }
};