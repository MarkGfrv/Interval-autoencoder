#pragma once
#include "graph/ComputationGraph.hpp"
#include <memory>

/**
 * @brief Обёртка для узла графа.
 * Хранит идентификатор (ID) узла в графе вычислений.
 * Позволяет писать обычные математические выражения (c = a * b), скрывая взаимодействие с графом вычислений.
 */
class GraphInterval {
public:
    NodeID id;

    GraphInterval() : id(0) {}
    GraphInterval(NodeID _id) : id(_id) {}
    
    /**
     * @brief Регистрирует новый интервал в графе.
     * @param val Значение интервала.
     * @param is_param Тип узла (параметр сети или нет).
     * 
     * - `true` (Параметр): вес или смещение. Не очищается после каждого шага оптимизатора.
     * 
     * - `false` (Входные данные). Будут удалены после полного шага оптимизатора.
     */
    GraphInterval(const Interval& val, bool is_param = false) {
        if (is_param) {
            id = ComputationGraph::get().create_param(val);
        } else {
            id = ComputationGraph::get().create_op(OpType::INPUT, {}, val);
        }
    }

    /**
     * @brief Операция сложения в графе.
     * 
     * 1. Получает текущие значения операндов `a` и `b` из графа.
     * 
     * 2. Вычисляет результат сложения.
     * 
     * 3. Регистрирует в графе операцию сложения `ADD` и в качестве родителей узла `a.id` и `b.id`.
     * 
     * @param a Первый операнд.
     * @param b Второй операнд.
     * @return Ссылка на результат операции. 
     */
    static GraphInterval add(GraphInterval a, GraphInterval b) {
        auto& cg = ComputationGraph::get();
        Interval res = cg.get_node(a.id).value + cg.get_node(b.id).value;
        return GraphInterval(cg.create_op(OpType::ADD, {a.id, b.id}, res));
    }

    /**
     * @brief Операция умножения в графе.
     * 
     * Выполняет умножение интервалов и регистрирует в графе операцию умножения `MUL`.
     * @param a Первый операнд.
     * @param b Второй операнд.
     * @return Ссылка на результат операции.
     */
    static GraphInterval mul(GraphInterval a, GraphInterval b) {
        auto& cg = ComputationGraph::get();
        Interval res = cg.get_node(a.id).value * cg.get_node(b.id).value;
        return GraphInterval(cg.create_op(OpType::MUL, {a.id, b.id}, res));
    }
    
    /**
     * @brief f-переход в графе.
     * 
     * Выполняет разбиение интервала на `factor` частей. Регистрирует в графе операцию `SPLIT`.
     * @param factor Количество частей для разбиения.
     * @return Ссылка на результат операции.
     */
    GraphInterval split(int factor) {
        auto& cg = ComputationGraph::get();
        Interval res = cg.get_node(id).value.split(DyadicRational(factor));
        return GraphInterval(cg.create_op(OpType::SPLIT, {id}, res));
    }

    /**
     * @brief Слияние интервалов в графе.
     * 
     * Выполняет слияние интервалов. Регистрирует в графе операцию `MERGE`.
     * @param a узел графа, подинтервалы которого подлежат слиянию.
     * @param strict тип слияния:
     * 
     * - `true` - Слияние только перекрывающихся интервалов.
     * 
     * - `false` - Слияние всех касающихся и пересекающихся интервалов.
     * @return Ссылка на результат операции.
     */
    static GraphInterval merge(GraphInterval a, bool strict) {
        auto& cg = ComputationGraph::get();
        Interval res = cg.get_node(a.id).value.merge(strict);
        return GraphInterval(cg.create_op(OpType::MERGE, {a.id}, res));
    }

    /**
     * @brief Создаёт в графе узел ошибки.
     * @param input Входной интервал сети.
     * @param sub_idx Индекс конкретного подинтервала, к которому привязана ошибка.
     * @param type Тип функции потерь (0:Recon, 1:Width, 2:Cover).
     * @param target Истинное значение.
     * @param weight Вес данной ошибки.
     * @return Ссылка на созданный узел ошибки.
     */
    static GraphInterval create_component_loss(GraphInterval input, size_t sub_idx, int type, DyadicRational target, DyadicRational weight) {
        auto& cg = ComputationGraph::get();
        Node& node = cg.get_node(input.id);
        
        SimpleInterval sub;
        if (sub_idx < node.value.sub_intervals.size()) {
            sub = node.value.sub_intervals[sub_idx];
        } else {
            return GraphInterval(cg.create_op(OpType::LOSS, {input.id}, Interval()));
        }

        DyadicRational val(0);
        if (type == 0) {
            DyadicRational mid = (sub.l + sub.u) * DyadicRational(1, 1);
            DyadicRational err = mid - target;
            val = (err * err) * weight;
        } else if (type == 1) {
            DyadicRational w = sub.u - sub.l;
            DyadicRational err = w - target;
            val = (err * err) * weight;
        } else if (type == 2) {
            DyadicRational l_viol = (sub.l > target) ? (sub.l - target) : DyadicRational(0);
            DyadicRational u_viol = (sub.u < target) ? (target - sub.u) : DyadicRational(0);
            val = ((l_viol * l_viol) + (u_viol * u_viol)) * weight;
        }

        LossMeta meta = {type, target, weight, sub_idx};
        return GraphInterval(cg.create_op(OpType::LOSS, {input.id}, Interval(val, val), meta));
    }

    /**
     * @brief Получение количества подинтервалов в узле.
     */
    size_t get_sub_count() const { 
        return ComputationGraph::get().get_node(id).value.sub_intervals.size(); 
    }
    
    std::pair<DyadicRational, DyadicRational> get_sub_bounds(size_t i) {
        auto& val = ComputationGraph::get().get_node(id).value;
        if (i >= val.sub_intervals.size()) return {DyadicRational(0), DyadicRational(0)};
        return {val.sub_intervals[i].l, val.sub_intervals[i].u};
    }
    
    DyadicRational get_global_lower() const { 
        return ComputationGraph::get().get_node(id).value.global_min(); 
    }

    void backward() {
        ComputationGraph::get().add_grad(id, Interval(DyadicRational(1), DyadicRational(1)));
        ComputationGraph::get().backward_pass();
    }
};

// Упрощение записи: позволяет писать операции в виде "a + b" вместо "GraphInterval::add(a, b)"
inline GraphInterval operator+(GraphInterval a, GraphInterval b) { return GraphInterval::add(a, b); }
inline GraphInterval operator*(GraphInterval a, GraphInterval b) { return GraphInterval::mul(a, b); }