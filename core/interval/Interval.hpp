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
struct SimpleInterval {
    DyadicRational l;
    DyadicRational u;
    bool lb; bool ub;

    SimpleInterval() : l(0), u(0), lb(true), ub(true) {}
    SimpleInterval(const DyadicRational& _l, const DyadicRational& _u, bool _lb = true, bool _ub = true) 
        : l(_l), u(_u), lb(_lb), ub(_ub) {}

    /**
     * @brief Сложение простых интервалов.
     * Выполняет операцию [a, b] + [c, d] = [a + b, c + d].
     * Для типов границ используется логическое И - если хотя бы одна граница открыта, в результате она тоже открыта.
     */
    SimpleInterval operator+(const SimpleInterval& other) const {
        return SimpleInterval(l + other.l, u + other.u, lb && other.lb, ub && other.ub);
    }

    /**
     * @brief Вычитание простых интервалов.
     * Выполняет операцию [a, b] - [c, d] = [a - b, c - d].
     * Для типов границ используется логическое И - если хотя бы одна граница открыта, в результате она тоже открыта.
     */
    SimpleInterval operator-(const SimpleInterval& other) const {
        return SimpleInterval(l - other.u, u - other.l, lb && other.ub, ub && other.lb);
    }

    /**
     * @brief Умножение простых интервалов.
     * Выполяет операцию [a, b] * [c, d] = [min(a*c, a*d, b*c, b*d), max(a*c, a*d, b*c, b*d)].
     */
    SimpleInterval operator*(const SimpleInterval& other) const {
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

        return SimpleInterval(min_v, max_v, new_lb, new_ub);
    }

    /**
     * @brief Проверяет, пересекаются ли интервалы или касаются друг друга.
     * Используется для последующего слияния интервалов.
     * @param other Другой интервал для проверки.
     * @result true, если интервалы имеют общие точки или их границы касаются.
     */
    bool intersects(const SimpleInterval& other) const {
        if (u < other.l || l > other.u) return false;
        
        if (u == other.l) return ub || other.lb;
        if (l == other.u) return lb || other.ub;
        
        return true;
    }

    /**
     * @brief Проверка наличия отношения вложенности между двумя интервалами.
     * Используется для слияния перекрывающихся интервалов.
     * @param other Другой интервал для проверки.
     * @result true, если один из интервалов содержит другой.
     */
    bool contains_or_is_contained(const SimpleInterval& other) const {
        bool this_contains_other = (l <= other.l) && (u >= other.u);
        bool other_contains_this = (other.l <= l) && (other.u >= u);
        return this_contains_other || other_contains_this;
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
 * Содержит вектор простых интервалов `SimpleInterval`.
 */
class Interval {
public:
    std::vector<SimpleInterval> sub_intervals;

    Interval() {}
    Interval(const SimpleInterval& s) { sub_intervals.push_back(s); }
    Interval(const DyadicRational& l, const DyadicRational& u, bool lb=true, bool ub=true) {
        sub_intervals.emplace_back(l, u, lb, ub);
    }
    Interval(const std::vector<SimpleInterval>& subs) : sub_intervals(subs) {}

    /**
     * @brief Оператор сложения двух составных интервалов.
     * При этом каждый подинтервал первого интервала складывается с каждым подинтервалом второго.
     * @param other Другой интервал для сложения.
     * @result Результат сложения интервалов.
     */
    Interval operator+(const Interval& other) const {
        Interval result;
        result.sub_intervals.reserve(sub_intervals.size() * other.sub_intervals.size());
        for (const auto& s1 : sub_intervals) {
            for (const auto& s2 : other.sub_intervals) {
                result.sub_intervals.push_back(s1 + s2);
            }
        }
        return result;
    }

    /**
     * @brief Оператор вычитания двух составных интервалов.
     * При из каждого подинтервала первого интервала вычитается каждый подинтервал второго.
     * @param other Другой интервал для вычитания.
     * @result Результат вычитания интервалов.
     */
    Interval operator-(const Interval& other) const {
        Interval result;
        result.sub_intervals.reserve(sub_intervals.size() * other.sub_intervals.size());
        for (const auto& s1 : sub_intervals) {
            for (const auto& s2 : other.sub_intervals) {
                result.sub_intervals.push_back(s1 - s2);
            }
        }
        return result;
    }

    /**
     * @brief Оператор умножения двух составных интервалов.
     * При этом каждый подинтервал первого интервала умножается на каждый подинтервал второго.
     * @param other Другой интервал для умножения.
     * @result Результат умножения интервалов.
     */
    Interval operator*(const Interval& other) const {
        Interval result;
        result.sub_intervals.reserve(sub_intervals.size() * other.sub_intervals.size());
        for (const auto& s1 : sub_intervals) {
            for (const auto& s2 : other.sub_intervals) {
                result.sub_intervals.push_back(s1 * s2);
            }
        }
        return result;
    }

    /**
     * @brief Слияние интервалов.
     * @param strict Режим слияния:
     * 
     * - true: сливает только перекрывающиеся интервалы.
     * 
     * - false: сливает все интервалы, которые касаются или пересекаются.
     * @return Новый `Interval`.
     */
    Interval merge(bool strict) const {
        if (sub_intervals.empty()) return *this;
        auto sorted = sub_intervals;
        
        std::sort(sorted.begin(), sorted.end(), [](const SimpleInterval& a, const SimpleInterval& b){
            if (a.l != b.l) return a.l < b.l;
            return a.u < b.u;
        });

        Interval result;
        SimpleInterval current = sorted[0];

        for (size_t i = 1; i < sorted.size(); ++i) {
            SimpleInterval next = sorted[i];
            bool should_merge = false;

            if (strict) should_merge = current.contains_or_is_contained(next);
            else should_merge = current.intersects(next);

            if (should_merge) {
                if (next.l < current.l) { current.l = next.l; current.lb = next.lb; }
                if (next.u > current.u) { current.u = next.u; current.ub = next.ub; }
                else if (next.u == current.u && next.ub) current.ub = true;
                
                if (current.l == next.l) current.lb = current.lb || next.lb;
            } else {
                result.sub_intervals.push_back(current);
                current = next;
            }
        }
        result.sub_intervals.push_back(current);
        return result;
    }

    /**
     * @brief f-переход.
     * Разбивает каждый подинтервал на `dh` частей.
     * @param dh_rat Количество частей для разбиения.
     * @return Новый `Interval`.
     */
    Interval split(const DyadicRational& dh_rat) const {
        int dh = static_cast<int>(dh_rat.to_double_approx()); 
        if (dh <= 1) return *this;
        Interval result;
        for (const auto& sub : sub_intervals) {
            DyadicRational width = sub.u - sub.l;
            DyadicRational step = width.division(dh_rat, 32 + sub.l.p);
            DyadicRational curr_l = sub.l;
            for (int i=0; i<dh; ++i) {
                DyadicRational curr_u = (i == dh - 1) ? sub.u : curr_l + step;
                bool lb = (i == 0) ? sub.lb : true;
                bool ub = (i == dh - 1) ? sub.ub : false;
                result.sub_intervals.emplace_back(curr_l, curr_u, lb, ub);
                curr_l = curr_u;
            }
        }
        return result;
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
        DyadicRational m = sub_intervals[0].l;
        for (const auto& s : sub_intervals) if (s.l < m) m = s.l;
        return m;
    }

    /**
     * @brief Вычисление глобвльной верхней границы всех подинтервалов.
     * Используется в процессе нормализации градиентов.
     */
    DyadicRational global_max() const {
        if (sub_intervals.empty()) return DyadicRational(0);
        DyadicRational m = sub_intervals[0].u;
        for (const auto& s : sub_intervals) if (s.u > m) m = s.u;
        return m;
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