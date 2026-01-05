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
     * @brief Распределение градиента от узла к родителям.
     * Для каждой операции определяется, как изменение результата влияет на аргументы.
     * 
     * * Алгоритм:
     * 1. Сложение (Z = X + Y): градиент (dLoss/dZ) передаётся без изменений на X и Y, т.к. dZ/dX = 1.
     * 2. Умножение (Z = X * Y):
     * - Градиент для X = (dLoss/dZ) * Y.
     * - Градиент для Y = (dLoss/dZ) * X.
     * 3. Loss - источник градиента. Вычисляется производная ошибки по выходу сети dLoss/dOutput. Зависит от типа ошибки, например,
     * для Recon Loss частная производная по границам имеет вид: dLoss/dL = dLoss/dU = w * (Mid - Target)
     * 4. SPLIT/MERGE - градиент передаётся без изменения масштаба.
     */
    void distribute_grad(Node& node) {
        if (node.type == OpType::ADD) {
            add_grad(node.parents[0], node.grad);
            add_grad(node.parents[1], node.grad);
        }

        else if (node.type == OpType::MUL) {
            Node& p0 = ledger.at(node.parents[0]);
            Node& p1 = ledger.at(node.parents[1]);
            add_grad(node.parents[0], node.grad * p1.value);
            add_grad(node.parents[1], node.grad * p0.value);
        }

        else if (node.type == OpType::SPLIT || node.type == OpType::MERGE) {
             add_grad(node.parents[0], node.grad);
        }

        else if (node.type == OpType::LOSS) {
            LossMeta& m = node.loss_data;
            Node& parent = ledger.at(node.parents[0]);
            
            if (m.sub_idx >= parent.value.sub_intervals.size()) return;
            
            SimpleInterval sub = parent.value.sub_intervals[m.sub_idx];
            DyadicRational dL_dl(0), dL_du(0);
            
            if (m.type == 0) {
                DyadicRational mid = (sub.l + sub.u) * DyadicRational(1, 1);
                DyadicRational err = mid - m.target;
                dL_dl = m.weight * err; 
                dL_du = m.weight * err;
            } else if (m.type == 1) {
                DyadicRational width = sub.u - sub.l;
                DyadicRational err = width - m.target;
                DyadicRational two(2);
                dL_dl = m.weight * two * err * DyadicRational(-1);
                dL_du = m.weight * two * err;
            } else if (m.type == 2) {
                DyadicRational l_viol = (sub.l > m.target) ? (sub.l - m.target) : DyadicRational(0);
                DyadicRational u_viol = (sub.u < m.target) ? (m.target - sub.u) : DyadicRational(0);
                DyadicRational two(2);
                if (l_viol > DyadicRational(0)) dL_dl = m.weight * two * l_viol;
                if (u_viol > DyadicRational(0)) dL_du = m.weight * two * u_viol * DyadicRational(-1);
            }
            
            DyadicRational inc = node.grad.global_min(); 
            add_grad(node.parents[0], Interval(SimpleInterval(dL_dl * inc, dL_du * inc)));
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
    NodeID create_param(const Interval& val) {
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
    NodeID create_op(OpType type, const std::vector<NodeID>& parents, const Interval& val, LossMeta l_meta = {}) {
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
    void add_grad(NodeID id, const Interval& g) {
        if (ledger.find(id) == ledger.end()) return;
        Node& node = ledger[id];
        if (node.grad.sub_intervals.empty()) node.grad = g;
        else {
            node.grad = node.grad + g;
            node.grad = node.grad.merge(true);
        }
    }

    /**
     * @brief Запуск полного обратного прохода.
     * Проходит по всему реестру узлов в обратном порядке.
     */
    void backward_pass() {
        for (auto it = ledger.rbegin(); it != ledger.rend(); ++it) {
            Node& node = it->second;
            
            if (node.grad.sub_intervals.empty()) continue;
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
                it->second.grad = Interval();
                ++it;
            }
        }
        current_time = 1;
    }
};

ComputationGraph* ComputationGraph::instance_ = nullptr;
