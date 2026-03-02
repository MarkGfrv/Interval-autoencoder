#pragma once

#include <cmath>

#include "graph/ComputationGraph.hpp"
#include <memory>

/**
 * @brief Обёртка для узла графа.
 * Хранит идентификатор (ID) узла в графе вычислений.
 * Позволяет писать обычные математические выражения (c = a * b), скрывая взаимодействие с графом вычислений.
 */
class GraphInterval {
private:
    /**
     * @brief Вычисляет n-ое число Бернулли. Используется при разложении сигмоиды.
     * Вычисляется через биномиальные коэффициенты: B_m = (- 1 / (m + 1)) * (сумма по k от 0 до m - 1 выражения (C(m + 1, k) * B_k))
     * C(m + 1, k) - число сочетаний из m + 1 по k. C(m + 1, k) = ((m + 1)!) / ((k!) * (((m + 1) - k)!))
     * Что можно расписать как: C(m + 1, k) = ((произведение от (((m + 1) - k) + 1) до (m + 1)) / k!)
     * @param index Порядковый номер числа.
     * @return Соответствующее число Бернулли.
     */
    static DyadicRational get_bernoulli_number(int index) {
        static std::vector<DyadicRational> cache;

        if (cache.empty()) {
            cache.push_back(DyadicRational(1, 0));
        }

        if (index < cache.size()) {
            return cache[index];
        }

        DyadicRational one(1, 0);

        for (int m = cache.size(); m <= index; ++m) {
            DyadicRational sub_sum(0, 0);

            for (int k = 0; k < m; ++k) {
                unsigned long long N = m + 1;
                unsigned long long K_comb = k;
                unsigned long long nCr = 1;

                if (K_comb > N - K_comb) K_comb = N - K_comb;
                for (unsigned long long i = 1; i < K_comb; ++i) {
                    nCr = nCr * (N - i + 1) / i;
                }

                sub_sum = sub_sum + (DyadicRational(nCr, 0) * cache[k]);
            }

            DyadicRational factor = one.division(DyadicRational(m + 1, 0), 32);
            DyadicRational B_m = (DyadicRational(0) - sub_sum) * factor;
            
            cache.push_back(B_m);
        }

        return cache[index];
    }

    /**
     * @brief Общий вид разложения арктангенса в ряд Тейлора.
     * Ряд сходится при |x| < 1.
     * Формула разложения: arctgx = (сумма по n от 0 до ∞ (((-1)^n / (2n + 1)) * x^(2n + 1)))
     */
    MultiHInterval arctan_series(const MultiHInterval& x) {
        DyadicRational epsilon(1, 14);
        MultiHInterval sum_acc(DyadicRational(0, 0), DyadicRational(0, 0));

        MultiHInterval x_pow = x;
        MultiHInterval x_sq = x * x;

        DyadicRational sign(1, 0);  // Знак (-1)^n, n начинается с нуля
        DyadicRational minus_one(-1, 0);
        DyadicRational one(1, 0);

        int max_iter = 20;

        for (int n = 0; n < max_iter; ++n) {
            DyadicRational divisor(2 * n + 1, 0);

            DyadicRational inv_div = one.division(divisor, 64);  // 1 / (2n + 1)
            DyadicRational coeff_val = inv_div * sign;  //  (-1)^n * (1 / (2n + 1))

            MultiHInterval term = x_pow * MultiHInterval(coeff_val, coeff_val);  // (-1)^n * (1 / (2n + 1)) * x^(2n + 1)
            
            sum_acc = sum_acc + term;  // Суммирование

            DyadicRational max_abs = term.global_max().abs();
            DyadicRational min_abs = term.global_min().abs();
            DyadicRational impact = (max_abs > min_abs) ? max_abs : min_abs;
            
            if (impact < epsilon) break;

            sign = sign * minus_one;
            x_pow = x_pow * x_sq;
        }

        return sum_acc;
    }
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
        return GraphInterval(cg.create_op(OpType::ADD, {a.id, b.id}, std::move(res)));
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
        return GraphInterval(cg.create_op(OpType::SUB, {a.id, b.id}, std::move(res)));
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
        return GraphInterval(cg.create_op(OpType::PAIRED_SUB, {a.id, b.id}, std::move(res)));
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
        return GraphInterval(cg.create_op(OpType::MUL, {a.id, b.id}, std::move(res)));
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
        return GraphInterval(cg.create_op(OpType::DIV, {a.id, b.id}, std::move(res)));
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
        return GraphInterval(cg.create_op(OpType::FISSION, {id}, std::move(res)));
    }

    /**
     * @brief Слияние интервалов в графе.
     * 
     * Выполняет слияние интервалов. Регистрирует в графе операцию `MERGE`.
     * @param a узел графа, подинтервалы которого подлежат слиянию.
     * @return Ссылка на результат операции.
     */
    static GraphInterval fusion(GraphInterval a) {
        auto& cg = ComputationGraph::get();
        MultiHInterval res = cg.get_node(a.id).value.fusion();
        return GraphInterval(cg.create_op(OpType::FUSION, {a.id}, std::move(res)));
    }

    GraphInterval relu() {
        auto& cg = ComputationGraph::get();
        const MultiHInterval& val = cg.get_node(id).value;
        MultiHInterval res;
        res.sub_intervals.reserve(val.sub_intervals.size());
        DyadicRational zero(0,0);
        for(const auto& sub : val.sub_intervals) {
            DyadicRational new_l = (sub.l < zero) ? zero : sub.l;
            DyadicRational new_u = (sub.u < zero) ? zero : sub.u;
            res.sub_intervals.emplace_back(new_l, new_u, sub.lb, sub.ub);
        }
        return GraphInterval(cg.create_op(OpType::RELU, {id}, std::move(res)));
    }

    /**
     * @brief Сигмоидальная функция активации (Разложение в ряд Тейлора).
     * Ряд сходится при |x| < π. Обрезается при |x| > 2.8.
     * Формула разложения: σ(x) = 1/2 + (сумма по n от n = 1 до ∞ ((((2^(2n) - 1) * B_2n) / (2n)!) * x^(2n - 1))).
     * где B_2n - знаковое число Бернулли с индексом 2n.
     * Вычисляется через биномиальные коэффициенты: B_m = (- 1 / (m + 1)) * (сумма по k от 0 до m - 1 выражения (C(m + 1, k) * B_k)).
     * C(m + 1, k) - число сочетаний из m + 1 по k. C(m + 1, k) = ((m + 1)!) / ((k!) * (((m + 1) - k)!)).
     * Что можно расписать как: C(m + 1, k) = ((произведение от (((m + 1) - k) + 1) до (m + 1)) / k!).
     */
    GraphInterval sigmoid() {
        auto& cg = ComputationGraph::get();
        const MultiHInterval& x_val = cg.get_node(id).value;
        
        DyadicRational epsilon(1, 14);
        DyadicRational limit_bound(2.8);
        DyadicRational neg_limit = DyadicRational(0) - limit_bound;

        if (x_val.global_min() >= limit_bound) {
            return GraphInterval(cg.create_op(OpType::SIGMOID, {id}, MultiHInterval(DyadicRational(1), DyadicRational(1))));
        }

        if (x_val.global_max() <= neg_limit) {
            return GraphInterval(cg.create_op(OpType::SIGMOID, {id}, MultiHInterval(DyadicRational(0), DyadicRational(0))));
        }

        MultiHInterval sum_acc(DyadicRational(1, 1), DyadicRational(1, 1)); 
        
        MultiHInterval x_pow = x_val;
        MultiHInterval x_sq = x_val * x_val;
        
        DyadicRational fact(1, 0);
        DyadicRational one(1, 0);
        
        int max_iter = 15; 

        for (int n = 1; n <= max_iter; ++n) {
            int k = 2 * n;
            
            if (n == 1) {
                fact = DyadicRational(2, 0);
            } else {
                fact = fact * DyadicRational(k - 1) * DyadicRational(k);  // (2n)!
            }

            DyadicRational Bn = get_bernoulli_number(k);

            DyadicRational two_pow_2n(1, -k);  // 2^(2n)
            DyadicRational multiplier = two_pow_2n - one;  // (2^(2n) - 1)

            DyadicRational inv_fact = one.division(fact, 64);   //  (1 / (2n)!)
            DyadicRational coeff_val = multiplier * Bn * inv_fact;  //  (((2^(2n) - 1) * B_2n) / (2n)!)
            
            MultiHInterval term = x_pow * MultiHInterval(coeff_val, coeff_val);  // ((((2^(2n) - 1) * B_2n) / (2n)!) * x^(2n - 1))
            
            sum_acc = sum_acc + term;  // Суммирование

            DyadicRational max_abs = term.global_max().abs();
            DyadicRational min_abs = term.global_min().abs();
            DyadicRational impact = (max_abs > min_abs) ? max_abs : min_abs;
            
            if (impact < epsilon) {
                break;
            }

            x_pow = x_pow * x_sq;
        }

        return GraphInterval(cg.create_op(OpType::SIGMOID, {id}, std::move(sum_acc)));
    }

    /**
     * @brief Гиперболический тангенс (Разложение в ряд Тейлора).
     * Ряд сходится при |x| < π / 2. Обрезается при |x| > 1.55.
     * Формула разложения: tanhx = (сумма по n от 1 до ∞ (((2^(2n) * (2^(2n) - 1) * B_2n) / (2n)!) * x^(2n - 1))).
     * где B_2n - знаковое число Бернулли с индексом 2n.
     * Вычисляется через биномиальные коэффициенты: B_m = (- 1 / (m + 1)) * (сумма по k от 0 до m - 1 выражения (C(m + 1, k) * B_k)).
     * C(m + 1, k) - число сочетаний из m + 1 по k. C(m + 1, k) = ((m + 1)!) / ((k!) * (((m + 1) - k)!)).
     * Что можно расписать как: C(m + 1, k) = ((произведение от (((m + 1) - k) + 1) до (m + 1)) / k!).
     */
    GraphInterval tanh() {
        auto& cg = ComputationGraph::get();
        const MultiHInterval& x_val = cg.get_node(id).value;

        DyadicRational epsilon(1, 14);      
        
        DyadicRational limit_bound(1.55); 
        DyadicRational neg_limit = DyadicRational(0) - limit_bound;

        if (x_val.global_min() >= limit_bound) {
            return GraphInterval(cg.create_op(OpType::TANH, {id}, MultiHInterval(DyadicRational(1), DyadicRational(1))));
        }

        if (x_val.global_max() <= neg_limit) {
            DyadicRational minus_one = DyadicRational(0) - DyadicRational(1);
            return GraphInterval(cg.create_op(OpType::TANH, {id}, MultiHInterval(minus_one, minus_one)));
        }

        MultiHInterval sum_acc(DyadicRational(0, 0), DyadicRational(0, 0)); // 0
        
        MultiHInterval x_pow = x_val;         
        MultiHInterval x_sq = x_val * x_val;  
        
        DyadicRational fact(1, 0);            
        DyadicRational one(1, 0);
        
        int max_iter = 20; 

        for (int n = 1; n <= max_iter; ++n) {
            int k = 2 * n; 
            
            if (n == 1) fact = DyadicRational(2, 0);
            else fact = fact * DyadicRational(k - 1) * DyadicRational(k);  //  (2n)!

            DyadicRational Bn = get_bernoulli_number(k);

            DyadicRational four_pow_n(1, -k);
            DyadicRational term_part = four_pow_n - one;  //  (2^(2n) - 1)
            DyadicRational numerator = Bn * four_pow_n * term_part;  //  B_(2n) * 2^(2n) * (2^(2n) - 1)

            DyadicRational inv_fact = one.division(fact, 64);  //  (1 / (2n)!)
            DyadicRational coeff_val = numerator * inv_fact;  // B_(2n) * 2^(2n) * (2^(2n) - 1) * (1 / (2n)!)
            
            MultiHInterval term = x_pow * MultiHInterval(coeff_val, coeff_val);  //  B_(2n) * 2^(2n) * (2^(2n) - 1) * (1 / (2n)!) * x^(2n - 1)
            
            sum_acc = sum_acc + term;  //  Суммирование

            DyadicRational max_abs = term.global_max().abs();
            DyadicRational min_abs = term.global_min().abs();
            DyadicRational impact = (max_abs > min_abs) ? max_abs : min_abs;
            
            if (impact < epsilon) break;

            x_pow = x_pow * x_sq;
        }

        return GraphInterval(cg.create_op(OpType::TANH, {id}, std::move(sum_acc)));
    }

    /**
     * @brief Арктангенс (Разложение в ряд Тейлора).
     * Использует готовую функцию для разложения в ряд, написанную выше.
     * Всего 3 возможных случая:
     * 1. (для |x| < 0.7). arctgx = (сумма по n от 0 до ∞ (((-1)^n / (2n + 1)) * x^(2n + 1)))
     * 2. (для 0.7 <= |x| <= 1.4). arctgx = +-π / 4 + (сумма по n от 0 до ∞ (((-1)^n / (2n + 1)) * ((|x| - 1) / (|x| + 1))^(2n + 1)))
     * 3. (для |x| > 1.4). arctgx = +-π / 2 - (сумма по n от 0 до ∞ (((-1)^n / (2n + 1)) * (1 / |x|)^(2n + 1)))
     */
    GraphInterval arctan() {
        auto& cg = ComputationGraph::get();
        const MultiHInterval& x_val = cg.get_node(id).value;

        MultiHInterval arg;
        DyadicRational offset(0);  //  Смещение: +-π / 4, +-π / 2 или отсутствует.
        DyadicRational series_sign(1);  // Знак для ряда (+ в первом и втором случае, - в третьем).

        DyadicRational max_val = x_val.global_max();
        DyadicRational min_val = x_val.global_min();

        DyadicRational pi_over_2(M_PI_2);  //  π / 2
        DyadicRational pi_over_4(M_PI_4);  //  π / 4
        DyadicRational neg_pi_over_2(-M_PI_2);  //  -π / 2
        DyadicRational neg_pi_over_4(-M_PI_4);  //  -π / 4

        // |x| > 1.4
        if (min_val >= DyadicRational(1.4)) {
            arg = MultiHInterval(DyadicRational(1), DyadicRational(1)) / x_val;  
            offset = pi_over_2;
            series_sign = DyadicRational(-1);
        } 
        else if (max_val <= DyadicRational(-1.4)) {
            arg = MultiHInterval(DyadicRational(1), DyadicRational(1)) / x_val;  
            offset = neg_pi_over_2;
            series_sign = DyadicRational(-1);
        } 
        // 0.7 <= |x| <= 1.4
        else if (min_val >= DyadicRational(0.7)) {
            arg = (x_val - MultiHInterval(DyadicRational(1), DyadicRational(1))) / 
                  (x_val + MultiHInterval(DyadicRational(1), DyadicRational(1)));
            offset = pi_over_4;
        }
        else if (max_val <= DyadicRational(-0.7)) {
            arg = (x_val + MultiHInterval(DyadicRational(1), DyadicRational(1))) / 
                  (x_val - MultiHInterval(DyadicRational(1), DyadicRational(1))); 
            offset = neg_pi_over_4;
        }
        // |x| < 0.7
        else {
            arg = x_val;
        }

        MultiHInterval approx = arctan_series(arg);

        MultiHInterval res;
        if (offset == DyadicRational(0) && series_sign == DyadicRational(1)) {
            res = approx;
        } else {
            res = MultiHInterval(offset, offset) + (approx * MultiHInterval(series_sign, series_sign));
        }

        return GraphInterval(cg.create_op(OpType::ARCTAN, {id}, std::move(res)));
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

        return GraphInterval(cg.create_op(OpType::LOSS, {input.id}, std::move(loss_val), meta));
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