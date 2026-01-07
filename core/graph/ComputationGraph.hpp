#pragma once
#include "Node.hpp"
#include <map>
#include <vector>
#include <algorithm>
#include <iostream>
#include <fstream>

/**
 * @brief Класс, реализующий граф вычислений. Хранит:
 * 
 * - Список узлов и их уникальных идентификаторов.
 * 
 * - Глобальный счётчик для генерации идентификаторов.
 * 
 * - Текущее логическое время.
 * 
 * - Файл для записи истории.
 * 
 * Его задачи:
 * 
 * - Хранить реестр всех операций в памяти.
 * 
 * - Генерировать для узлов уникальные идентификаторы.
 * 
 * - Управлять логическим временем.
 * 
 * - Сохранять историю обучения сети.
 */
class ComputationGraph {
private:
    std::map<NodeID, Node> ledger;
    NodeID next_id = 1;
    TimeStamp current_time = 1;
    
    std::ofstream history_log;
    
    static ComputationGraph* instance_;

    /**
     * @brief Добавление градиента в конкретную ячейку вектора градиентов узла.
     * Например, если часть ошибки порождена подинтервалом родителя с индексом 3, то ошибка может быть
     * возвращена только в третий слот.
     */
    void add_grad_at_index(NodeID id, size_t idx, const HeteroInterval& g_val) {
        if (ledger.find(id) == ledger.end()) return;
        Node& node = ledger[id];
        if (node.grad.sub_intervals.size() != node.value.sub_intervals.size()) {
             node.grad = node.value.create_zeros_filled_interval();
        }
        if (idx < node.grad.sub_intervals.size()) {
            node.grad.sub_intervals[idx] = node.grad.sub_intervals[idx] + g_val;
        }
    }

    /**
     * @brief Распределение градиента от узла к родителям.
     * Для каждой операции определяется, как изменение результата влияет на аргументы.
     * 
     * * Алгоритм:
     * 1. Сложение (Z = X + Y): градиент (dLoss/dZ) передаётся без изменений на X и Y, т.к. dZ/dX = 1.
     * 2. Умножение (Z = X * Y):
     * - Градиент для X = (dLoss/dZ) * Y.
     * - Градиент для Y = (dLoss/dZ) * X.
     * 3. Деление (Z = X / Y):
     * - Градиент для X = (dLoss/dZ) * (1/Y).
     * - Градиент для Y = (dLoss/dZ) * (-X/Y^2).
     * 4. Loss - источник градиента. Вычисляется производная ошибки по выходу сети dLoss/dOutput. Зависит от типа ошибки, например,
     * для Recon Loss частная производная по границам имеет вид: dLoss/dL = dLoss/dU = w * (Mid - Target)
     * 5. FISSION/FUSION - градиент передаётся без изменения масштаба.
     * 6. SIGMOID - grad * S * (1 - S).
     * 7. TANH - grad * (1 - tanh(x)^2).
     * 8. ARCTAN - grad * (1 / (1 + X^2)).
     */
    void distribute_grad(Node& node) {
        const auto& lineage_data = node.value.lineage;

        for (size_t k = 0; k < node.value.sub_intervals.size(); ++k) {
            HeteroInterval grad_k = node.grad.sub_intervals[k]; 
            
            DyadicRational zero(0);
            if (grad_k.l == zero && grad_k.u == zero) continue;

            if (k >= lineage_data.size()) continue;
            
            const std::vector<size_t>& p_idx = lineage_data[k];
            if (node.type == OpType::ADD) {
                add_grad_at_index(node.parents[0], p_idx[0], grad_k);
                add_grad_at_index(node.parents[1], p_idx[1], grad_k);
            }
            else if (node.type == OpType::SUB) {
                add_grad_at_index(node.parents[0], p_idx[0], grad_k);
                
                HeteroInterval minus_one(DyadicRational(-1), DyadicRational(-1));
                add_grad_at_index(node.parents[1], p_idx[1], grad_k * minus_one);
            }
            else if (node.type == OpType::PAIRED_SUB) {
                add_grad_at_index(node.parents[0], p_idx[0], grad_k);
                
                HeteroInterval minus_one(DyadicRational(-1), DyadicRational(-1));
                add_grad_at_index(node.parents[1], p_idx[1], grad_k * minus_one);
            }
            else if (node.type == OpType::MUL) {
                Node& parent_X = ledger.at(node.parents[0]);
                Node& parent_Y = ledger.at(node.parents[1]);
                
                HeteroInterval val_x = parent_X.value.sub_intervals[p_idx[0]];
                HeteroInterval val_y = parent_Y.value.sub_intervals[p_idx[1]];
                
                add_grad_at_index(node.parents[0], p_idx[0], grad_k * val_y);
                add_grad_at_index(node.parents[1], p_idx[1], grad_k * val_x);
            }
            else if (node.type == OpType::DIV) {
                Node& parent_X = ledger.at(node.parents[0]);
                Node& parent_Y = ledger.at(node.parents[1]);
                
                HeteroInterval val_x = parent_X.value.sub_intervals[p_idx[0]];
                HeteroInterval val_y = parent_Y.value.sub_intervals[p_idx[1]];
                
                HeteroInterval one(DyadicRational(1), DyadicRational(1));
                
                add_grad_at_index(node.parents[0], p_idx[0], grad_k * (one / val_y));
                
                HeteroInterval minus_one(DyadicRational(-1), DyadicRational(-1));
                HeteroInterval num = val_x * minus_one;
                HeteroInterval den = val_y * val_y;
                add_grad_at_index(node.parents[1], p_idx[1], grad_k * (num / den));
            }

            else if (node.type == OpType::FISSION) {
                add_grad_at_index(node.parents[0], p_idx[0], grad_k);
            }
            else if (node.type == OpType::FUSION) {
                for (size_t origin_idx : p_idx) {
                    add_grad_at_index(node.parents[0], origin_idx, grad_k);
                }
            }

            else if (node.type == OpType::RELU) {
                add_grad_at_index(node.parents[0], p_idx[0], grad_k);
            }
            else if (node.type == OpType::SIGMOID) {
                HeteroInterval sig = node.value.sub_intervals[k];
                HeteroInterval one(DyadicRational(1), DyadicRational(1));
                
                HeteroInterval derivative = sig * (one - sig);
                add_grad_at_index(node.parents[0], p_idx[0], grad_k * derivative);
            }
            else if (node.type == OpType::TANH) {
                HeteroInterval th = node.value.sub_intervals[k];
                HeteroInterval one(DyadicRational(1), DyadicRational(1));
                
                HeteroInterval derivative = one - th.pow(2);
                add_grad_at_index(node.parents[0], p_idx[0], grad_k * derivative);
            }
            else if (node.type == OpType::ARCTAN) {
                Node& input_node = ledger.at(node.parents[0]);
                HeteroInterval x = input_node.value.sub_intervals[p_idx[0]];
                
                HeteroInterval one(DyadicRational(1), DyadicRational(1));
                HeteroInterval denom = one + x.pow(2);
                HeteroInterval derivative = one / denom;
                
                add_grad_at_index(node.parents[0], p_idx[0], grad_k * derivative);
            }
        }
        
        if (node.type == OpType::LOSS) {
            LossMeta& m = node.loss_data;
            Node& parent = ledger.at(node.parents[0]);
            
            if (m.sub_idx >= parent.value.sub_intervals.size()) return;
            
            HeteroInterval sub = parent.value.sub_intervals[m.sub_idx];
            
            DyadicRational dL_dl(0), dL_du(0);
            
            if (m.type == 0) { // Reconstruction Loss: (mid - target)^2
                DyadicRational mid = (sub.l + sub.u) * DyadicRational(1, 1);
                DyadicRational err = mid - m.target;

                dL_dl = m.weight * err; 
                dL_du = m.weight * err;
            } 
            else if (m.type == 1) { // Width Loss: (width - target)^2
                DyadicRational w = sub.u - sub.l;
                DyadicRational err = w - m.target;
                DyadicRational two(2);
                
                dL_dl = m.weight * two * err * DyadicRational(-1);
                dL_du = m.weight * two * err;
            } 
            else if (m.type == 2) { // Coverage Loss
                DyadicRational l_viol = (sub.l > m.target) ? (sub.l - m.target) : DyadicRational(0);
                DyadicRational u_viol = (sub.u < m.target) ? (m.target - sub.u) : DyadicRational(0);
                DyadicRational two(2);
                
                if (l_viol > DyadicRational(0)) dL_dl = m.weight * two * l_viol;
                
                if (u_viol > DyadicRational(0)) dL_du = m.weight * two * u_viol * DyadicRational(-1);
            }
            DyadicRational inc = node.grad.global_min(); 
            
            add_grad_at_index(node.parents[0], m.sub_idx, HeteroInterval(dL_dl * inc, dL_du * inc));
        }
    }

public:
    static ComputationGraph& get() {
        if (!instance_) instance_ = new ComputationGraph();
        return *instance_;
    }

    ComputationGraph() {
        history_log.open("training_history.bin", std::ios::binary | std::ios::out);
    }
    
    ~ComputationGraph() {
        if (history_log.is_open()) history_log.close();
    }

    /**
     * @brief Создаёт узел параметра (вес/смещение) с логическим временем равным 0.
     * Нулевое логическое время защищает параметры от очистки временных узлов.
     * @param val начальное значение.
     * @return ID созданного узла.
     */
    NodeID create_param(const MultiHInterval& val) {
        NodeID id = next_id++;
        ledger[id] = Node(id, 0, OpType::PARAM, {}, val);
        return id;
    }

    /**
     * @brief Создаёт узел операции с логическим временем равным Time = max(parents_time) + 1.
     * Такой подход гарантирует соблюдение причинно-следственных связей - причина записана всегда раньше следствия.
     * @param type Тип операции.
     * @param parents Список ID родителей.
     * @param val Результат операции.
     * @param l_meta Данные для функции потерь.
     * @return ID созданного узла.
     */
    NodeID create_op(OpType type, const std::vector<NodeID>& parents, const MultiHInterval& val, LossMeta l_meta = {}) {
        NodeID id = next_id++;
        
        TimeStamp max_parent_time = 0;
        for(auto p : parents) {
            if (ledger.count(p)) {
                max_parent_time = std::max(max_parent_time, ledger.at(p).time);
            }
        }
        current_time = std::max(current_time, max_parent_time + 1);
        
        Node node(id, current_time, type, parents, val, l_meta);
        ledger[id] = node;
        
        if (history_log.is_open()) node.serialize(history_log);
        return id;
    }

    Node& get_node(NodeID id) { 
        return ledger.at(id); 
    }
    
    /**
     * @brief Накопление градиента в узле. Если градиент уже есть, он суммируется с новым.
     * @param id ID целевого узла.
     * @param g Добавляемый градиент.
     */
    void add_grad(NodeID id, const MultiHInterval& g) {
        if (ledger.find(id) == ledger.end()) return;
        Node& node = ledger[id];
        if (node.grad.sub_intervals.size() == g.sub_intervals.size()) {
             for(size_t i=0; i<node.grad.sub_intervals.size(); ++i) {
                 node.grad.sub_intervals[i] = node.grad.sub_intervals[i] + g.sub_intervals[i];
             }
        } else {
             node.grad = g; 
        }
    }

    /**
     * @brief Запуск полного обратного прохода.
     * Проходит по всему реестру узлов в обратном порядке.
     */
    void backward_pass() {
        for (auto it = ledger.rbegin(); it != ledger.rend(); ++it) {
            Node& node = it->second;
            if (node.type == OpType::PARAM || node.type == OpType::INPUT) continue;
            distribute_grad(node);
        }
    }

    /**
     * @brief Очистка временных узлов (имеющих логическое время Time > 0).
     * Необходимо вызывать после каждого шага обучения во избежании переполнения.
     */
    void clear_intermediate() {
        auto it = ledger.begin();
        while (it != ledger.end()) {
            if (it->second.time > 0) {
                it = ledger.erase(it);
            } else {
                it->second.grad = it->second.value.create_zeros_filled_interval();
                ++it;
            }
        }
        current_time = 1;
    }
};

ComputationGraph* ComputationGraph::instance_ = nullptr;