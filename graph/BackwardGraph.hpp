#pragma once
#include <unordered_map>
#include <map>
#include <vector>
#include <iostream>
#include <deque>
#include "../dyadic_rational/DyadicRational.hpp"

using TimeStamp = size_t;
using NodeID = uint64_t;

/**
 * Структура, которая хранит состояние узла в определённый момент времени.
 * initialized - флаг, который позволяет отличить нулевые значения от ещё не вычисленных.
 */
struct NodeState {
    DyadicRational value_l;
    DyadicRational value_u;

    DyadicRational grad_l;
    DyadicRational grad_u;

    bool initialized = false;

    NodeState() : value_l(0), value_u(0), grad_l(0), grad_u(0) {}
};

/**
 * Узел графа обратного прохода. Хранит идентификатор узла для связи с графом прямого прохода, а также историю - 
 * множество состояний узла в различные моменты времени.
 */
struct BackwardNode {
    NodeID id;

    std::map<TimeStamp, NodeState> history;

    BackwardNode(NodeID _id): id(_id) {}

    BackwardNode() : id(0) {}

    NodeState& get_at(TimeStamp t) {
        return history[t];
    }

    bool has_time (TimeStamp t) const {
        return history.find(t) != history.end();
    }

    /**
     * Очищение истории узла для всех моментов времени ранее момента времени t.
     * Используется для избежания накладных расходов памяти на хранение полной истории узла.
     */
    void prune_before(TimeStamp t) {
        auto it = history.begin();
        while(it != history.end() && it->first < t) {
            it = history.erase(it);
        }
    }
};

/**
 * Граф обратного прохода. Хранит множество состояний для каждого узла. Узлы хранятся в деке.
 */
class BackwardGraph {
private:
    std::deque<BackwardNode> nodes;

    void ensure_node_exists(NodeID id) {
        if (id >= nodes.size()) {
            size_t current_size = nodes.size();
            
            for (size_t i = current_size; i <= id; ++i) {
                nodes.emplace_back(i); 
            }
        }
    }

public:
    BackwardGraph() {}

    BackwardNode& get_node_ref(NodeID id) {
        ensure_node_exists(id);
        return nodes[id];
    }

    /**
     * Чтение значения узла.
     * Возвращает пару значений для узла по его идентификатору id в момент времени time.
     */
    std::pair<DyadicRational, DyadicRational> get_value(NodeID id, TimeStamp time) {
        if (id >= nodes.size()) return {DyadicRational(0), DyadicRational(0)};
        
        BackwardNode& node = nodes[id];

        if (!node.has_time(time)) return {DyadicRational(0), DyadicRational(0)};
        
        NodeState& s = node.get_at(time);
        return {s.value_l, s.value_u};
    }

    /**
     * Запись значения. Выполняется чтение значения узла в момент времени t и запись в момент времени t + 1.
     */
    void set_value(NodeID id, TimeStamp time, const DyadicRational& l, const DyadicRational& u) {
        ensure_node_exists(id);
        
        NodeState& s = nodes[id].get_at(time);
        s.value_l = l;
        s.value_u = u;
        s.initialized = true;
    }

    /**
     * Накопление градиентов.
     */
    void add_gradient(NodeID id, TimeStamp time, const DyadicRational& gl, const DyadicRational& gu) {
        ensure_node_exists(id);
        
        NodeState& s = nodes[id].get_at(time);
        s.grad_l = s.grad_l + gl;
        s.grad_u = s.grad_u + gu;
    }

    /**
     * Чтение градиентов.
     * Метод возвращает накопленные градиенты.
     */
    std::pair<DyadicRational, DyadicRational> get_gradient(NodeID id, TimeStamp time) {
        if (id >= nodes.size()) return {DyadicRational(0), DyadicRational(0)};
        
        BackwardNode& node = nodes[id];
        if (!node.has_time(time)) return {DyadicRational(0), DyadicRational(0)};
        
        NodeState& s = node.get_at(time);
        return {s.grad_l, s.grad_u};
    }
    
    /**
     * Очищает историю всех узлов графа для всех моментов времени ранее t.
     */
    void prune_graph(TimeStamp threshold_time) {
        for (auto& node : nodes) {
            node.prune_before(threshold_time);
        }
    }
    
    void clear() {
        nodes.clear();
    }
};