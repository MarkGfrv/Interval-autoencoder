#pragma once
#include "../../dyadic_rational/DyadicRational.hpp"
#include <vector>
#include <algorithm>
#include <iostream>
#include <fstream>

/**
 * Класс, представляющий атомарный (простой) интервал.
 * Хранит значения границ в виде двоично-рациональных чисел и типы границ (true - закрытые).
 */
struct HeteroInterval {
    DyadicRational l;
    DyadicRational u;
    bool lb; bool ub;

    HeteroInterval() : l(0), u(0), lb(true), ub(true) {}
    HeteroInterval(const DyadicRational& _l, const DyadicRational& _u, bool _lb = true, bool _ub = true) 
        : l(_l), u(_u), lb(_lb), ub(_ub) {}

    /**
     * @brief Сложение простых интервалов.
     * Выполняет операцию [a, b] + [c, d] = [a + b, c + d].
     * Для типов границ используется логическое И - если хотя бы одна граница открыта, в результате она тоже открыта.
     */
    HeteroInterval operator+(const HeteroInterval& other) const {
        return HeteroInterval(l + other.l, u + other.u, lb && other.lb, ub && other.ub);
    }

    /**
     * @brief Вычитание простых интервалов.
     * Выполняет операцию [a, b] - [c, d] = [a - d, b - c].
     * Для типов границ используется логическое И - если хотя бы одна граница открыта, в результате она тоже открыта.
     */
    HeteroInterval operator-(const HeteroInterval& other) const {
        return HeteroInterval(l - other.u, u - other.l, lb && other.ub, ub && other.lb);
    }

    /**
     * @brief Умножение простых интервалов.
     * Выполяет операцию [a, b] * [c, d] = [min(a*c, a*d, b*c, b*d), max(a*c, a*d, b*c, b*d)].
     */
    HeteroInterval operator*(const HeteroInterval& other) const {
        DyadicRational p1 = l * other.l;
        DyadicRational p2 = l * other.u;
        DyadicRational p3 = u * other.l;
        DyadicRational p4 = u * other.u;

        bool b1 = lb && other.lb;
        bool b2 = lb && other.ub;
        bool b3 = ub && other.lb;
        bool b4 = ub && other.ub;

        DyadicRational min_v = std::min({p1, p2, p3, p4});
        DyadicRational max_v = std::max({p1, p2, p3, p4});

        bool new_lb = false;
        bool new_ub = false;

        if (p1 == min_v) new_lb = new_lb || b1;
        if (p2 == min_v) new_lb = new_lb || b2;
        if (p3 == min_v) new_lb = new_lb || b3;
        if (p4 == min_v) new_lb = new_lb || b4;

        if (p1 == max_v) new_ub = new_ub || b1;
        if (p2 == max_v) new_ub = new_ub || b2;
        if (p3 == max_v) new_ub = new_ub || b3;
        if (p4 == max_v) new_ub = new_ub || b4;

        return HeteroInterval(min_v, max_v, new_lb, new_ub);
    }

    /**
     * @brief Деление простых интервалов.
     * Выполняет операцию [a, b] / [c, d] = [a, b] * [1/c, 1/d] = [min(a/c, a/d, b/c, b/d), max(a/c, a/d, b/c, b/d)]
     */
    HeteroInterval operator/(const HeteroInterval& other) const {
        DyadicRational zero(0);

        if (other.l < zero && other.u > zero) {
             throw std::runtime_error("Division error: divisor contains zero.");
        }

        if (other.l == zero && other.u == zero) {
             throw std::runtime_error("Division error: division by zero interval.");
        }

        if (other.l == zero || other.u == zero) {
             throw std::runtime_error("Division error: divisor bound is zero.");
        }

        DyadicRational one(1, 0);
        DyadicRational inv_l = one.division(other.u, 32); 
        DyadicRational inv_u = one.division(other.l, 32);

        HeteroInterval inv_other(inv_l, inv_u, other.ub, other.lb);

        return (*this) * inv_other;
    }

    /**
     * @brief Операция возведения интервала в степень.
     * 
     * - Если k = 0, то для любого ненулевого интервала результат: [a, b]^0 = [1, 1].
     * 
     * - Если k - нечётное число (k = 2n + 1), то результат: [a, b]^(2n + 1) = [a^(2n + 1), b^(2n + 1)].
     * 
     * - Если k - чётное число (k = 2n) и интервал полностью положителен, то результат: [a, b]^(2n) = [a^(2n), b^(2n)].
     * 
     * - Если k - чётное число и интервал полностью отрицателен, то результат: [a, b]^(2n) = [b^(2n), a^(2n)].
     * 
     * - Если k - чётное число и интервал содержит ноль, то результат: [a, b]^(2n) = [0, max(a^(2n), b^(2n))].
     * @param k Показатель степени.
     * @return Возведённое в степень число.
     */
    HeteroInterval pow(int k) const {
        if (k == 0) return HeteroInterval(DyadicRational(1, 0), DyadicRational(1, 0), true, true);

        if (k % 2 != 0) {
            return HeteroInterval(l.pow(k), u.pow(k), lb, ub);
        } else {
            DyadicRational zero(0, 0);
            if (l >= zero) {
                return HeteroInterval(l.pow(k), u.pow(k), lb, ub);
            } else if (u <= zero) {
                return HeteroInterval(u.pow(k), l.pow(k), ub, lb);
            } else {
                DyadicRational val_l = l.pow(k);
                DyadicRational val_u = u.pow(k);
                DyadicRational max_val;
                bool max_flag;

                if (val_l > val_u) { max_val = val_l; max_flag = lb; } 
                else if (val_u > val_l) { max_val = val_u; max_flag = ub; } 
                else { max_val = val_l; max_flag = lb || ub; }

                return HeteroInterval(zero, max_val, true, max_flag);
            }
        }
    }

    /**
     * @brief Проверяет, пересекаются ли интервалы или касаются друг друга.
     * Используется для последующего слияния интервалов.
     * @param other Другой интервал для проверки.
     * @result true, если интервалы имеют общие точки или их границы касаются.
     */
    bool intersects(const HeteroInterval& other) const {
        if (u < other.l || l > other.u) return false;
        
        if (u == other.l) return ub || other.lb;
        if (l == other.u) return lb || other.ub;
        
        return true;
    }

    /**
     * @brief Сериализация в бинарный поток.
     * Сохраняет состояние интервала для записи истории обучения.
     */
    void serialize(std::ofstream& out) const {
        l.serialize(out); u.serialize(out);
        unsigned char flags = (lb ? 1 : 0) | (ub ? 2 : 0);
        out.write(reinterpret_cast<const char*>(&flags), 1);
    }

    /**
     * @brief Десериализация из бинарного потока.
     * Восстанавливает состояние интервала при чтении истории.
     */
    void deserialize(std::ifstream& in) {
        l.deserialize(in); u.deserialize(in);
        unsigned char flags;
        in.read(reinterpret_cast<char*>(&flags), 1);
        lb = (flags & 1); ub = (flags & 2);
    }
};

/**
 * Класс, представляющий сложный интервал.
 * Содержит вектор простых интервалов `HeteroInterval`, а также вектор индексов родителей для каждого подинтервала.
 */
class MultiHInterval {
public:
    std::vector<HeteroInterval> sub_intervals;

    std::vector<std::vector<size_t>> lineage;

    MultiHInterval() {}
    MultiHInterval(const HeteroInterval& s) { sub_intervals.push_back(s); }
    MultiHInterval(const DyadicRational& l, const DyadicRational& u, bool lb=true, bool ub=true) {
        sub_intervals.emplace_back(l, u, lb, ub);
    }
    MultiHInterval(const std::vector<HeteroInterval>& subs) : sub_intervals(subs) {}
    MultiHInterval(std::vector<HeteroInterval>&& subs) : sub_intervals(std::move(subs)) {}

    /**
     * @brief Структура для возврата результата вычисления оболочки (глобальной нижней и верхней границ).
     * Хранит сам интервал оболочки и индексы подинтервалов, задавших глобальные минимум и максимум.
     */
    struct HullResult {
        HeteroInterval val;
        size_t min_idx;
        size_t max_idx;
    };

    /**
     * @brief Вычисление выпуклой оболочки (глобальных минимума и максимума) для мульти-интервала.
     * @param limit Количество интервалов сначала, для которых будет вычислена оболочка.
     * Если limit = 0, в расчёт оболочки включаются все интервалы.
     */
    HullResult get_hull(size_t limit = 0) const {
        if (sub_intervals.empty()) return {HeteroInterval(), 0, 0};

        size_t n = (limit == 0 || limit > sub_intervals.size()) ? sub_intervals.size() : limit;

        size_t min_idx = 0;
        size_t max_idx = 0;
        bool min_lb = sub_intervals[0].lb;
        bool max_ub = sub_intervals[0].ub;

        for (size_t i = 1; i < n; ++i) {
            const auto& sub = sub_intervals[i];

            if (sub.l < sub_intervals[min_idx].l) {
                min_idx = i;
                min_lb = sub.lb;
            } else if (sub.l == sub_intervals[min_idx].l) {
                min_lb = min_lb || sub.lb;
            }

            if (sub.u > sub_intervals[max_idx].u) {
                max_idx = i;
                max_ub = sub.ub;
            } else if (sub.u == sub_intervals[max_idx].u) {
                max_ub = max_ub || sub.ub;
            }
        }
        return {HeteroInterval(sub_intervals[min_idx].l, sub_intervals[max_idx].u, min_lb, max_ub), min_idx, max_idx};
    }

    /**
     * @brief Оператор сложения двух составных интервалов.
     * При этом каждый подинтервал первого интервала складывается с каждым подинтервалом второго.
     * @param other Другой интервал для сложения.
     * @result Результат сложения интервалов.
     */
    MultiHInterval operator+(const MultiHInterval& other) const {
        MultiHInterval res;
        size_t N = sub_intervals.size();
        size_t M = other.sub_intervals.size();

        if (N == 0 || M == 0) return res;

        if (N == 1 || M == 1) {
            res.sub_intervals.reserve(N * M);
            res.lineage.reserve(N * M);
            for (size_t i = 0; i < N; ++i) {
                for (size_t j = 0; j < M; ++j) {
                    res.sub_intervals.push_back(sub_intervals[i] + other.sub_intervals[j]);
                    res.lineage.push_back({i, i, j, j});
                }
            }
            return res;
        }

        res.sub_intervals.reserve(N + M);
        res.lineage.reserve(N + M);

        HullResult d_hull = this->get_hull();
        HullResult c_partial = other.get_hull(M - 1);

        for (size_t j = 0; j < M; ++j) {
            res.sub_intervals.push_back(d_hull.val + other.sub_intervals[j]);
            res.lineage.push_back({d_hull.min_idx, d_hull.max_idx, j, j});
        }

        for (size_t i = 0; i < N; ++i) {
            res.sub_intervals.push_back(sub_intervals[i] + c_partial.val);
            res.lineage.push_back({i, i, c_partial.min_idx, c_partial.max_idx});
        }
        
        return res;
    }

    /**
     * @brief Оператор вычитания двух составных интервалов.
     * При из каждого подинтервала первого интервала вычитается каждый подинтервал второго.
     * @param other Другой интервал для вычитания.
     * @result Результат вычитания интервалов.
     */
    MultiHInterval operator-(const MultiHInterval& other) const {
        MultiHInterval res;
        res.sub_intervals.reserve(sub_intervals.size() * other.sub_intervals.size());
        res.lineage.reserve(sub_intervals.size() * other.sub_intervals.size());

        for (size_t i = 0; i < sub_intervals.size(); ++i) {
            for (size_t j = 0; j < other.sub_intervals.size(); ++j) {
                res.sub_intervals.push_back(sub_intervals[i] - other.sub_intervals[j]);
                res.lineage.push_back({i, j});
            }
        }
        return res;
    }

    /**
     * @brief Оператор вычитания двух составных интервалов покомпонентно.
     * Вычитаются подинтервалы с одинаковыми индексами.
     * @param other Другой интервал для вычитания.
     * @result Результат вычитания интервалов.
     */
    MultiHInterval paired_sub(const MultiHInterval& other) const {
        MultiHInterval res;
        if (sub_intervals.size() != other.sub_intervals.size()) return res;
        for (size_t i = 0; i < sub_intervals.size(); ++i) {
            res.sub_intervals.push_back(sub_intervals[i] - other.sub_intervals[i]);
            res.lineage.push_back({i, i}); 
        }
        return res;
    }

    /**
     * @brief Оператор умножения двух составных интервалов.
     * При этом каждый подинтервал первого интервала умножается на каждый подинтервал второго.
     * @param other Другой интервал для умножения.
     * @result Результат умножения интервалов.
     */
    MultiHInterval operator*(const MultiHInterval& other) const {
        MultiHInterval res;
        res.sub_intervals.reserve(sub_intervals.size() * other.sub_intervals.size());
        res.lineage.reserve(sub_intervals.size() * other.sub_intervals.size());

        for (size_t i = 0; i < sub_intervals.size(); ++i) {
            for (size_t j = 0; j < other.sub_intervals.size(); ++j) {
                res.sub_intervals.push_back(sub_intervals[i] * other.sub_intervals[j]);
                res.lineage.push_back({i, j});
            }
        }
        return res;
    }

    /**
     * @brief Оператор деления двух составных интервалов.
     * При этом каждый подинтервал первого интервала делится на каждый подинтервал второго.
     * @param other Другой интервал для деления.
     * @result Результат деления интервалов.
     */
    MultiHInterval operator/(const MultiHInterval& other) const {
        MultiHInterval res;
        res.sub_intervals.reserve(sub_intervals.size() * other.sub_intervals.size());
        res.lineage.reserve(sub_intervals.size() * other.sub_intervals.size());

        for (size_t i = 0; i < sub_intervals.size(); ++i) {
            for (size_t j = 0; j < other.sub_intervals.size(); ++j) {
                res.sub_intervals.push_back(sub_intervals[i] / other.sub_intervals[j]);
                res.lineage.push_back({i, j});
            }
        }
        return res;
    }

    /**
     * @brief Оператор возведения в степень составного интервала.
     * Выполняет возведение в указанную степень всех подинтервалов интервала.
     * @param k Показатель степени для возведения.
     * @result Результат возведения интервала в степень.
     */
    MultiHInterval pow(int k) const {
        MultiHInterval res;
        for (size_t i = 0; i < sub_intervals.size(); ++i) {
            res.sub_intervals.push_back(sub_intervals[i].pow(k));
            res.lineage.push_back({i});
        }
        return res;
    }

    /**
     * @brief Слияние интервалов.
     * Необходимое и достаточное условие - интервалы должны касаться либо пересекаться.
     * @return Новый `MultiHInterval`.
     */
    MultiHInterval fusion() const {
        if (sub_intervals.empty()) return *this;
        
        std::vector<size_t> sorted_indices(sub_intervals.size());
        for(size_t i = 0; i < sub_intervals.size(); ++i) {
            sorted_indices[i] = i;
        }

        std::sort(sorted_indices.begin(), sorted_indices.end(), [this](size_t a, size_t b){
            if (sub_intervals[a].l != sub_intervals[b].l) return sub_intervals[a].l < sub_intervals[b].l;
            return sub_intervals[a].u < sub_intervals[b].u;
        });

        MultiHInterval res;
        HeteroInterval current = sub_intervals[sorted_indices[0]];
        std::vector<size_t> current_contributors = {sorted_indices[0]};

        for (size_t i = 1; i < sorted_indices.size(); ++i) {
            size_t next_idx = sorted_indices[i];
            const auto& next_val = sub_intervals[next_idx];

            if (current.intersects(next_val)) {
                if (next_val.l < current.l) { current.l = next_val.l; current.lb = next_val.lb; }
                if (next_val.u > current.u) { current.u = next_val.u; current.ub = next_val.ub; }
                else if (next_val.u == current.u && next_val.ub) current.ub = true;
                if (current.l == next_val.l) current.lb = current.lb || next_val.lb;
                
                current_contributors.push_back(next_idx);
            } else {
                res.sub_intervals.push_back(std::move(current));
                res.lineage.push_back(std::move(current_contributors));
                current = next_val;
                current_contributors = {next_idx};
            }
        }
        res.sub_intervals.push_back(std::move(current));
        res.lineage.push_back(std::move(current_contributors));
        return res;
    }

    /**
     * @brief f-переход.
     * Разбивает каждый подинтервал на `dh` частей.
     * @param dh_rat Количество частей для разбиения.
     * @return Новый `MultiHInterval`.
     */
    MultiHInterval fission(const DyadicRational& dh_rat) const {
        int dh = static_cast<int>(dh_rat.to_double_approx()); 
        if (dh <= 1) {
            MultiHInterval copy = *this;
            for(size_t i=0; i<sub_intervals.size(); ++i) copy.lineage.push_back({i});
            return copy;
        }

        MultiHInterval res;
        for (size_t idx = 0; idx < sub_intervals.size(); ++idx) {
            const auto& sub = sub_intervals[idx];
            DyadicRational width = sub.u - sub.l;
            DyadicRational step = width.division(dh_rat, 32 + sub.l.p);
            DyadicRational curr_l = sub.l;
            for (int i=0; i<dh; ++i) {
                DyadicRational curr_u = (i == dh - 1) ? sub.u : curr_l + step;
                bool lb = (i == 0) ? sub.lb : true;
                bool ub = (i == dh - 1) ? sub.ub : false;
                
                res.sub_intervals.emplace_back(curr_l, curr_u, lb, ub);
                res.lineage.push_back({idx});
                curr_l = std::move(curr_u);
            }
        }
        return res;
    }

    /**
     * @brief Создаёт копию интервала. Подинтервалы в неё инициализируются нулями.
     */
    MultiHInterval create_zeros_filled_interval() const {
        MultiHInterval z;
        z.sub_intervals.reserve(sub_intervals.size());
        DyadicRational zero(0);
        for(size_t i=0; i<sub_intervals.size(); ++i) {
            z.sub_intervals.emplace_back(zero, zero);
        }
        return z;
    }
    
    /**
     * @brief Принудительное ограничение степени двойки чисел на границах интервала.
     * Двоично-рациональные числа могут бесконечно наращивать знаменатель (степень двойки)
     * при операциях умножения и деления. Метод необходим для предотвращения переполнения.
     * @param max_bits максимально допустимая степень двойки в знаменателе.
     */
    void limit_precision(int max_bits) {
        for(auto& s : sub_intervals) {
            s.l.limit_precision(max_bits);
            s.u.limit_precision(max_bits);
        }
    }
    
    /**
     * @brief Вычисление глобвльной нижней границы всех подинтервалов.
     * Используется в процессе нормализации градиентов.
     */
    DyadicRational global_min() const {
        if (sub_intervals.empty()) return DyadicRational(0);
        size_t m_idx = 0;
        for (size_t i = 1; i < sub_intervals.size(); ++i) {
            if (sub_intervals[i].l < sub_intervals[m_idx].l) m_idx = i;
        }
        return sub_intervals[m_idx].l;
    }

    /**
     * @brief Вычисление глобвльной верхней границы всех подинтервалов.
     * Используется в процессе нормализации градиентов.
     */
    DyadicRational global_max() const {
        if (sub_intervals.empty()) return DyadicRational(0);
        size_t m_idx = 0;
        for (size_t i = 1; i < sub_intervals.size(); ++i) {
            if (sub_intervals[i].u > sub_intervals[m_idx].u) m_idx = i;
        }
        return sub_intervals[m_idx].u;
    }

    /**
     * @brief Сериализация в бинарный поток всех подинтервалов текущего интервала.
     */
    void serialize(std::ofstream& out) const {
        uint32_t count = sub_intervals.size();
        out.write(reinterpret_cast<const char*>(&count), 4);
        for(const auto& s : sub_intervals) s.serialize(out);
    }

    /**
     * @brief Десериализация из бинарного потока сех подинтервалов текущего интервала.
     */
    void deserialize(std::ifstream& in) {
        uint32_t count;
        in.read(reinterpret_cast<char*>(&count), 4);
        sub_intervals.resize(count);
        for(auto& s : sub_intervals) s.deserialize(in);
    }
};