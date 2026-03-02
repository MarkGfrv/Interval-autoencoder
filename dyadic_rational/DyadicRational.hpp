#pragma once

#include "BigNum/BigNum.hpp"
#include <stdexcept>
#include <string>
#include <iostream>
#include <algorithm>
#include <cmath>

/**
 * Класс для представления двоично-рациональных чисел.
 * Двоично-рациональное число - число вида k/(2^p).
 * - k - число с произвольной точностью (BigNum).
 * - p - степень двойки (int64).
 * 
 * Такой формат позволяет выполнить сложение, вычитание и умножение.
 * Касательно BigNum (числителя):
 * при переводе происходит сдвиг на 53 бита (так как мантисса в типе double занимает 52 бита) -
 * это позволяет представить любое число типа double в целочисленном формате. Из полу-
 * чившегося числа отсекаются 32-битные числа и записываются в массив. Нулевой элемент
 * массива - биты 0-31; первый - биты 32-63... Для восстановления исходного числителя
 * необходимо просуммировать все числа массива, помноженные на (2^32)^i, где i - индекс
 * числа в массиве.
 */
class DyadicRational {
public:
    Bignum k;
    int64_t p;

private:
    /**
     * Функция для сокращения дроби, если числитель - чётное число.
     * Использует битовый сдвиг вправо для сокращения.
     */
    void normalize() {
        if (k == Bignum(0)) {
            p = 0;
            return;
        }
        
        int trailing_zeros = k.count_trailing_zeros();
        //int shift_amount = std::min((long long)trailing_zeros, p);

        if (trailing_zeros > 0) {
            k = k.shift_right(trailing_zeros);
            p -= trailing_zeros;
        }
    }

public:
    DyadicRational() : k(0), p(0) {}
    DyadicRational(const Bignum& num) : k(num), p(0) {}
    DyadicRational(long long num) : k(num), p(0) {}
    DyadicRational(int num) : k(static_cast<long long>(num)), p(0) {}

    /**
     * Конструктор двоично-рационального числа из double.
     * - Разбивает число double на мантиссу и экспоненту.
     * - Сдвигает мантиссу влево на 53 бита, преобразуя её в целое число.
     * - Корректирует p, чтобы компенсировать сдвиг.
     */
    DyadicRational(double d) {
        if (d == 0.0) {
            k = Bignum(0);
            p = 0;
            return;
        }
        int exp;
        double mantissa = std::frexp(d, &exp); 
        int64_t precision_bits = 53;
    
        double k_double = std::ldexp(mantissa, precision_bits);
        k = Bignum(static_cast<long long>(k_double));
        
        p = precision_bits - exp;
        normalize();
    }

    DyadicRational(const Bignum& num, int64_t exp) : k(num), p(exp) {
        normalize();
    }
    DyadicRational(long long num, int64_t exp) : k(num), p(exp) {
        normalize();
    }

    /**
     * Сложение двоично-рациональных чисел.
     * - Приводит дроби к одинаковой степени двойки p_max.
     * - Числитель дроби, степень двойки которой оказалась меньше сдвигается влево на (p_max - p) бит.
     * - Числители суммируются.
     */
    DyadicRational operator+(const DyadicRational& other) const {
        int64_t p_max = std::max(p, other.p);
        
        int64_t p_diff_1 = p_max - p;
        int64_t p_diff_2 = p_max - other.p;

        // k1' = k1 << p_diff_1
        Bignum k1_new = k.shift_left(p_diff_1); 
        Bignum k2_new = other.k.shift_left(p_diff_2);
        
        return DyadicRational(k1_new + k2_new, p_max); 
    }

    /**
     * Вычитание двоично-рациональных чисел.
     * - Приводит дроби к одинаковой степени двойки p_max.
     * - Числитель дроби, степень двойки которой оказалась меньше сдвигается влево на (p_max - p) бит.
     * - Числители вычитаются.
     */
    DyadicRational operator-(const DyadicRational& other) const {
        int64_t p_max = std::max(p, other.p);
        int64_t p_diff_1 = p_max - p;
        int64_t p_diff_2 = p_max - other.p;

        Bignum k1_new = k.shift_left(p_diff_1);
        Bignum k2_new = other.k.shift_left(p_diff_2);
        
        return DyadicRational(k1_new - k2_new, p_max);
    }
    
    DyadicRational operator-() const {
        return DyadicRational(-k, p); 
    }

    /**
     * Умножение двоично-рациональных чисел.
     * - Числители перемножаются.
     * - Степени двойки знаменателей складываются.
     */
    DyadicRational operator*(const DyadicRational& other) const {
        DyadicRational res(k * other.k, p + other.p);
        res.limit_mul_precision(64);
        return res;
    }

    /**
     * @brief Возведение двоично-рационального числа в степень.
     * Работает по формуле: (k / 2^p)^n = (k^n) / (2^(p*n))
     */
    DyadicRational pow(int exponent) const {
        if (exponent == 0) return DyadicRational(1);
        if (exponent < 0) throw std::runtime_error("Exponent can't be negative!");
        
        Bignum new_k = k.pow(exponent);
        int64_t new_p = p * exponent;
        
        return DyadicRational(new_k, new_p);
    }

    bool operator<(const DyadicRational& other) const {
        int64_t p_max = std::max(p, other.p);
        int64_t p_diff_1 = p_max - p;
        int64_t p_diff_2 = p_max - other.p;

        Bignum k1_new = k.shift_left(p_diff_1);
        Bignum k2_new = other.k.shift_left(p_diff_2);

        return k1_new < k2_new;
    }
    
    bool operator==(const DyadicRational& other) const {
        int64_t p_max = std::max(p, other.p);
        int64_t p_diff_1 = p_max - p;
        int64_t p_diff_2 = p_max - other.p;
        Bignum k1_new = k.shift_left(p_diff_1);
        Bignum k2_new = other.k.shift_left(p_diff_2);
        return k1_new == k2_new;
    }

    bool operator!=(const DyadicRational& other) const { return !(*this == other); }
    bool operator>(const DyadicRational& other) const { return other < *this; }
    bool operator<=(const DyadicRational& other) const { return !(*this > other); }
    bool operator>=(const DyadicRational& other) const { return !(*this < other); }

    std::string to_string_debug() const {
        return k.to_string_debug() + "/(2^" + std::to_string(p) + ")";
    }

    /**
     * Сохраняет число в бинарный поток в формате:
     * - k - BigNum.
     * - p - int64 (8 байт).
     */
    double to_double_approx() const {
        double k_double = k.to_double_approx();
        return std::ldexp(k_double, -p);
    }

    void serialize(std::ofstream& out) const {
        out.write(reinterpret_cast<const char*>(&p), sizeof(int64_t));
        k.serialize(out);
    }

    void deserialize(std::ifstream& in) {
        in.read(reinterpret_cast<char*>(&p), sizeof(int64_t));
        k.deserialize(in);
    }

    DyadicRational abs() const {
        return DyadicRational(k.abs(), p);
    }

    void limit_precision(int64_t max_p) {
        if (p <= max_p) return;

        std::cerr << "[WARNING] DyadicRational precision limit exceeded!" << std::endl;
        std::cerr << " Current p: " << p << ", Limit: " << max_p << std::endl;
        std::cerr << "Truncating precision..." << std::endl;

        int64_t diff = p - max_p;
        k = k.shift_right(static_cast<int>(diff));
        
        p = max_p;
        normalize(); 
    }

    void limit_mul_precision(int64_t max_p) {
        if (p <= max_p) return;
        int64_t diff = p - max_p;
        k = k.shift_right(static_cast<int>(diff));
        p = max_p;
        normalize();
    }

    DyadicRational division(const DyadicRational& other, int precision_bits = 32) const {
        if (other.k == Bignum(0)) {
            throw std::runtime_error("DyadicRational: Division by zero");
        }

        bool result_negative = (k.get_is_negative() != other.k.get_is_negative());

        Bignum num_abs = k.abs();
        Bignum den_abs = other.k.abs();

        int64_t target_shift = (other.p + precision_bits) - p;

        if (target_shift >= 0) {
            num_abs = num_abs.shift_left(target_shift);
        } else {
            den_abs = den_abs.shift_left(-target_shift);
        }

        Bignum quotient = num_abs / den_abs;
        Bignum remainder = num_abs % den_abs;

        Bignum remainder_x2 = remainder.shift_left(1);

        if (remainder_x2 >= den_abs) {
            quotient = quotient + Bignum(1);
        } 

        if (result_negative) {
            Bignum neg_quotient = -quotient;
            return DyadicRational(neg_quotient, precision_bits);
        }

        return DyadicRational(quotient, precision_bits);
    }
};

// Перегрузка для вывода в std::cout
inline std::ostream& operator<<(std::ostream& os, const DyadicRational& r) {
    os << r.to_string_debug();
    return os;
}