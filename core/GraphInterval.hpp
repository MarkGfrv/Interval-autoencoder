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
    GraphInterval(const MultiHInterval& val, bool is_param = false) {
        if (is_param) id = ComputationGraph::get().create_param(val);
        else id = ComputationGraph::get().create_op(OpType::INPUT, {}, val);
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
        MultiHInterval res = cg.get_node(a.id).value + cg.get_node(b.id).value;
        return GraphInterval(cg.create_op(OpType::ADD, {a.id, b.id}, res));
    }

    /**
     * @brief Операция вычитания в графе.
     * 
     * 1. Получает текущие значения операндов `a` и `b` из графа.
     * 
     * 2. Вычисляет результат вычитания.
     * 
     * 3. Регистрирует в графе операцию вычитания `SUB` и в качестве родителей узла `a.id` и `b.id`.
     * 
     * @param a Первый операнд.
     * @param b Второй операнд.
     * @return Ссылка на результат операции. 
     */
    static GraphInterval sub(GraphInterval a, GraphInterval b) {
        auto& cg = ComputationGraph::get();
        MultiHInterval res = cg.get_node(a.id).value - cg.get_node(b.id).value;
        return GraphInterval(cg.create_op(OpType::SUB, {a.id, b.id}, res));
    }

    /**
     * @brief Операция покомпонентного вычитания в графе.
     * 
     * 1. Получает текущие значения операндов `a` и `b` из графа.
     * 
     * 2. Вычисляет результат вычитания.
     * 
     * 3. Регистрирует в графе операцию покомпонентного вычитания `PAIRED_SUB` и в качестве родителей узла `a.id` и `b.id`.
     * 
     * @param a Первый операнд.
     * @param b Второй операнд.
     * @return Ссылка на результат операции. 
     */
    static GraphInterval paired_sub(GraphInterval a, GraphInterval b) {
        auto& cg = ComputationGraph::get();
        MultiHInterval res = cg.get_node(a.id).value.paired_sub(cg.get_node(b.id).value);
        return GraphInterval(cg.create_op(OpType::PAIRED_SUB, {a.id, b.id}, res));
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
        MultiHInterval res = cg.get_node(a.id).value * cg.get_node(b.id).value;
        return GraphInterval(cg.create_op(OpType::MUL, {a.id, b.id}, res));
    }

    /**
     * @brief Операция деления в графе.
     * 
     * Выполняет деление интервалов и регистрирует в графе операцию деления `DIV`.
     * @param a Первый операнд.
     * @param b Второй операнд.
     * @return Ссылка на результат операции.
     */
    static GraphInterval div(GraphInterval a, GraphInterval b) {
        auto& cg = ComputationGraph::get();
        MultiHInterval res = cg.get_node(a.id).value / cg.get_node(b.id).value;
        return GraphInterval(cg.create_op(OpType::DIV, {a.id, b.id}, res));
    }
    
    /**
     * @brief f-переход в графе.
     * 
     * Выполняет разбиение интервала на `factor` частей. Регистрирует в графе операцию `SPLIT`.
     * @param factor Количество частей для разбиения.
     * @return Ссылка на результат операции.
     */
    GraphInterval fission(int factor) {
        auto& cg = ComputationGraph::get();
        MultiHInterval res = cg.get_node(id).value.fission(DyadicRational(factor));
        return GraphInterval(cg.create_op(OpType::FISSION, {id}, res));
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
    static GraphInterval fusion(GraphInterval a, bool strict) {
        auto& cg = ComputationGraph::get();
        MultiHInterval res = cg.get_node(a.id).value.fusion(strict);
        return GraphInterval(cg.create_op(OpType::FUSION, {a.id}, res));
    }

    GraphInterval relu() {
        auto& cg = ComputationGraph::get();
        MultiHInterval val = cg.get_node(id).value;
        MultiHInterval res;
        DyadicRational zero(0,0);
        for(auto sub : val.sub_intervals) {
            DyadicRational new_l = (sub.l < zero) ? zero : sub.l;
            DyadicRational new_u = (sub.u < zero) ? zero : sub.u;
            res.sub_intervals.emplace_back(new_l, new_u, sub.lb, sub.ub);
        }
        return GraphInterval(cg.create_op(OpType::RELU, {id}, res));
    }

    /**
     * @brief Сигмоидальная функция активации (Разложение в ряд Тейлора до x^7).
     * Формула: 1/2 + x/4 - x^3/48 + x^5/480 - 17x^7/80640 + O(x^9)
     */
    GraphInterval sigmoid() {
        auto& cg = ComputationGraph::get();
        MultiHInterval x = cg.get_node(id).value;
        
        DyadicRational one(1, 0);
        
        MultiHInterval c0(DyadicRational(1, 1), DyadicRational(1, 1)); 
        MultiHInterval c1(DyadicRational(1, 2), DyadicRational(1, 2)); 

        DyadicRational val_1_48 = one.division(DyadicRational(48, 0), 64);
        MultiHInterval c3(val_1_48, val_1_48); 

        DyadicRational val_1_480 = one.division(DyadicRational(480, 0), 64);
        MultiHInterval c5(val_1_480, val_1_480);   

        DyadicRational val_17_80640 = DyadicRational(17, 0).division(DyadicRational(80640, 0), 64);
        MultiHInterval c7(val_17_80640, val_17_80640);

        MultiHInterval x3 = x.pow(3);
        MultiHInterval x5 = x.pow(5);
        MultiHInterval x7 = x.pow(7);

        // Полином: 0.5 + x*c1 - x^3*c3 + x^5*c5 - x^7*c7
        MultiHInterval term1 = x * c1;
        MultiHInterval term3 = x3 * c3;
        MultiHInterval term5 = x5 * c5;
        MultiHInterval term7 = x7 * c7;
        
        MultiHInterval res = c0 + term1 - term3 + term5 - term7;
        return GraphInterval(cg.create_op(OpType::SIGMOID, {id}, res));
    }

    /**
     * @brief Гиперболический тангенс (Разложение в ряд Тейлора до x^7).
     * Формула: x - x^3/3 + 2x^5/15 - 17x^7/315 + O(x^9)
     */
    GraphInterval tanh() {
        auto& cg = ComputationGraph::get();
        MultiHInterval x = cg.get_node(id).value;

        DyadicRational one(1, 0);
        
        DyadicRational val_1_3 = one.division(DyadicRational(3, 0), 64);
        MultiHInterval c3(val_1_3, val_1_3); 

        DyadicRational val_2_15 = DyadicRational(2, 0).division(DyadicRational(15, 0), 64);
        MultiHInterval c5(val_2_15, val_2_15);   

        DyadicRational val_17_315 = DyadicRational(17, 0).division(DyadicRational(315, 0), 64);
        MultiHInterval c7(val_17_315, val_17_315);

        MultiHInterval x3 = x.pow(3);
        MultiHInterval x5 = x.pow(5);
        MultiHInterval x7 = x.pow(7);

        // x - c3*x^3 + c5*x^5 - c7*x^7
        MultiHInterval res = x - (x3 * c3) + (x5 * c5) - (x7 * c7);
        return GraphInterval(cg.create_op(OpType::TANH, {id}, res));
    }

    /**
     * @brief Арктангенс (Разложение в ряд Тейлора до x^7).
     * Формула: x - x^3/3 + x^5/5 - x^7/7 + O(x^9)
     */
    GraphInterval arctan() {
        auto& cg = ComputationGraph::get();
        MultiHInterval x = cg.get_node(id).value;

        DyadicRational one(1, 0);

        DyadicRational val_1_3 = one.division(DyadicRational(3, 0), 64);
        MultiHInterval c3(val_1_3, val_1_3); 
        
        DyadicRational val_1_5 = one.division(DyadicRational(5, 0), 64);
        MultiHInterval c5(val_1_5, val_1_5); 

        DyadicRational val_1_7 = one.division(DyadicRational(7, 0), 64);
        MultiHInterval c7(val_1_7, val_1_7);

        MultiHInterval x3 = x.pow(3);
        MultiHInterval x5 = x.pow(5);
        MultiHInterval x7 = x.pow(7);

        // x - x^3/3 + x^5/5 - x^7/7
        MultiHInterval res = x - (x3 * c3) + (x5 * c5) - (x7 * c7);
        return GraphInterval(cg.create_op(OpType::ARCTAN, {id}, res));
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
        
        HeteroInterval sub;
        if (sub_idx < node.value.sub_intervals.size()) sub = node.value.sub_intervals[sub_idx];
        else return GraphInterval(cg.create_op(OpType::LOSS, {input.id}, MultiHInterval()));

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
        MultiHInterval loss_val(val, val);
        loss_val.lineage.push_back({sub_idx});

        return GraphInterval(cg.create_op(OpType::LOSS, {input.id}, loss_val, meta));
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
        ComputationGraph::get().add_grad(id, MultiHInterval(DyadicRational(1), DyadicRational(1)));
        ComputationGraph::get().backward_pass();
    }
};

// Упрощение записи: позволяет писать операции в виде "a + b" вместо "GraphInterval::add(a, b)"
inline GraphInterval operator+(GraphInterval a, GraphInterval b) { return GraphInterval::add(a, b); }
inline GraphInterval operator*(GraphInterval a, GraphInterval b) { return GraphInterval::mul(a, b); }
inline GraphInterval operator-(GraphInterval a, GraphInterval b) { return GraphInterval::sub(a, b); }
inline GraphInterval operator/(GraphInterval a, GraphInterval b) { return GraphInterval::div(a, b); }