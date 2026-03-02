#pragma once

#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <fstream>

/**
 * Класс для представления чисел произвольной точности в позиционной системе счисления
 * по основанию 2^32.Число хранится как динамический массив 32-битных чисел.
 */
class Bignum {
private:
    bool is_negative; 
    
    std::vector<uint32_t> limbs; 

    void trim_zeros() {
        while (!limbs.empty() && limbs.back() == 0) {
            limbs.pop_back();
        }
        if (limbs.empty()) {
            is_negative = false;
        }
    }

    static int count_zeros(uint32_t n) {
        if (n == 0) return 32;
        int zeros = 0;

        if ((n & 0xFFFF) == 0) { zeros += 16; n >>= 16; }
        if ((n & 0xFF) == 0) { zeros += 8; n >>= 8; }
        if ((n & 0xF) == 0) { zeros += 4; n >>= 4; }
        if ((n & 0x3) == 0) { zeros += 2; n >>= 2; }
        if ((n & 0x1) == 0) { zeros += 1; }

        return zeros;
    }

    Bignum subtract_positive(const Bignum& other) const {
        Bignum result;
        result.limbs.resize(limbs.size()); 
        
        int64_t borrow = 0;

        for (size_t i = 0; i < limbs.size(); ++i) {
            int64_t l_limb = limbs[i];
            int64_t r_limb = (i < other.limbs.size()) ? other.limbs[i] : 0;
            
            int64_t diff = l_limb - r_limb - borrow;
            

//            borrow = (diff < 0)? 1:0;
//            diff += (borrow << 32);
            if (diff < 0) {
                diff += (1ULL << 32);
                borrow = 1;
            } else {
                borrow = 0;
            }
            
            result.limbs[i] = static_cast<uint32_t>(diff);
        }
        
        result.trim_zeros();
        return result;
    }

    Bignum add_positive(const Bignum& other) const {
        Bignum result;
        uint64_t carry = 0; 
        size_t n = std::max(limbs.size(), other.limbs.size());
        
        for (size_t i = 0; i < n; ++i) {
            uint64_t l_limb = (i < limbs.size()) ? limbs[i] : 0;
            uint64_t r_limb = (i < other.limbs.size()) ? other.limbs[i] : 0;
            uint64_t sum = l_limb + r_limb + carry;
            
            result.limbs.push_back(static_cast<uint32_t>(sum)); 
            carry = (sum >> 32); 
        }
        
        if (carry > 0) {
            result.limbs.push_back(static_cast<uint32_t>(carry));
        }
        return result;
    }

    int abs_compare(const Bignum& other) const {
        if (limbs.size() > other.limbs.size()) return 1;
        if (limbs.size() < other.limbs.size()) return -1;
        
        for (int i = limbs.size() - 1; i >= 0; --i) {
            if (limbs[i] > other.limbs[i]) return 1;
            if (limbs[i] < other.limbs[i]) return -1;
        }
        return 0;
    }

    void divmod(const Bignum& dividend, const Bignum& divisor, Bignum& quotient, Bignum& remainder) const {
        if (divisor.limbs.empty()) { // divisor == 0
            throw std::runtime_error("Bignum: Деление на ноль!");
        }

        Bignum A = dividend.abs();
        Bignum B = divisor.abs();
        
        if (A < B) {
            quotient = Bignum(0);
            remainder = dividend;
            return;
        }
        if (A.limbs.empty()) {
            quotient = Bignum(0);
            remainder = Bignum(0);
            return;
        }

        quotient = Bignum(0);  
        remainder = Bignum(0); 

        for (int i = A.limbs.size() - 1; i >= 0; --i) {
            remainder = remainder.shift_left(32);
            remainder = remainder + Bignum(static_cast<long long>(A.limbs[i]));
            
            if (remainder < B) {
                quotient = quotient.shift_left(32);
            } else {
                uint64_t low = 0, high = 0xFFFFFFFF; 
                uint32_t q_digit = 0;
                
                while (low <= high) {
                    uint64_t mid_val = low + (high - low) / 2;
                    Bignum mid_bignum(static_cast<long long>(mid_val)); 
                    Bignum check = B * mid_bignum;

                    if (check <= remainder) {
                        q_digit = static_cast<uint32_t>(mid_val); 
                        low = mid_val + 1;
                    } else {
                        high = mid_val - 1;
                    }
                }
                
                quotient = quotient.shift_left(32);
                quotient = quotient + Bignum(static_cast<long long>(q_digit));
                remainder = remainder - (B * Bignum(static_cast<long long>(q_digit)));
            }
        }

        quotient.is_negative = (dividend.is_negative != divisor.is_negative);
        remainder.is_negative = dividend.is_negative;
        
        quotient.trim_zeros();
        remainder.trim_zeros();
    }


public:
    Bignum() : is_negative(false) {}

    Bignum(int n) : Bignum(static_cast<long long>(n)) {}

    Bignum(long long n) {
        is_negative = (n < 0);
       
        uint64_t val = static_cast<uint64_t>((n < 0) ? -(n+1) : n)+(is_negative?1:0); 

        while (val > 0) {
            limbs.push_back(static_cast<uint32_t>(val));
            val >>= 32;
        }
    }

    int count_trailing_zeros() const {
        if (limbs.empty()) return 0;

        int count = 0;
        for (uint32_t limb: limbs) {
            if (limb == 0) {
                count += 32;
            } else {
                count += count_zeros(limb);
                break;
            }
        }

        return count;
    }
    
    bool operator==(const Bignum& other) const {
        if (is_negative != other.is_negative || limbs.size() != other.limbs.size()) {
            return false;
        }
        for (size_t i = 0; i < limbs.size(); ++i) {
            if (limbs[i] != other.limbs[i]) {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const Bignum& other) const {
        return !(*this == other);
    }

    bool operator<(const Bignum& other) const {
        if (is_negative && !other.is_negative) return true;
        if (!is_negative && other.is_negative) return false;

        if (!is_negative) {
            int cmp = abs_compare(other);
            return cmp < 0;
        } else {
            int cmp = abs_compare(other);
            return cmp > 0;
        }
    }
    
    bool operator>(const Bignum& other) const { return other < *this; }
    bool operator<=(const Bignum& other) const { return !(*this > other); }
    bool operator>=(const Bignum& other) const { return !(*this < other); }
    
    Bignum operator-() const {
        Bignum result = *this;
        if (!result.limbs.empty()) {
            result.is_negative = !result.is_negative;
        }
        return result;
    }

    Bignum operator+(const Bignum& other) const {
        if (is_negative == other.is_negative) {
            Bignum result = add_positive(other);
            result.is_negative = is_negative; 
            return result;
        }

        int cmp = abs_compare(other);
        if (cmp > 0) {
            Bignum result = subtract_positive(other); 
            result.is_negative = is_negative;
            return result;
        } else if (cmp < 0) {
            Bignum result = other.subtract_positive(*this); 
            result.is_negative = other.is_negative;
            return result;
        } else {
            return Bignum(0);
        }
    }

    Bignum operator-(const Bignum& other) const {
        return *this + (-other);
    }

    Bignum operator*(const Bignum& other) const {
        if (limbs.empty() || other.limbs.empty()) {
            return Bignum(0);
        }

        Bignum result;
        result.is_negative = (is_negative != other.is_negative);
        result.limbs.resize(limbs.size() + other.limbs.size(), 0);

        for (size_t i = 0; i < limbs.size(); ++i) {
            uint64_t carry = 0; 
            for (size_t j = 0; j < other.limbs.size(); ++j) {
                uint64_t product = (uint64_t)limbs[i] * (uint64_t)other.limbs[j] 
                                 + result.limbs[i + j] 
                                 + carry;
                
                result.limbs[i + j] = static_cast<uint32_t>(product);
                carry = (product >> 32);
            }
            result.limbs[i + other.limbs.size()] = static_cast<uint32_t>(carry);
        }

        result.trim_zeros();
        return result;
    }
    
    Bignum operator/(const Bignum& other) const {
        Bignum quotient, remainder;
        divmod(*this, other, quotient, remainder);
        return quotient;
    }

    Bignum operator%(const Bignum& other) const {
        Bignum quotient, remainder;
        divmod(*this, other, quotient, remainder);
        return remainder;
    }

    /**
     * Проверка числа на чётность (последний бит - 0)
     * @return True, если число - чётное, False - в противном случае
     */
    bool is_even() const {
        if (limbs.empty()) {
            return true;
        }
        return (limbs[0] & 1) == 0;
    }

    /**
     * Сдвиг числа вправо на n бит (деление на 2^n)
     * 
     * @param n_bits Количество бит для сдвига
     * @return Число типа BigNum
     */
    Bignum shift_right(int n_bits) const {
        if (n_bits == 0 || limbs.empty()) return *this;
        if (n_bits < 0) throw std::runtime_error("Отрицательный сдвиг");
        
        int limb_shift = n_bits / 32;
        int bit_shift = n_bits % 32;

        if (limb_shift >= (int)limbs.size()) {
            return Bignum(0);
        }

        Bignum result;
        result.limbs.resize(limbs.size() - limb_shift);

        uint32_t carry = 0; 
        for (int i = (int)limbs.size() - 1; i >= limb_shift; --i) {
            uint64_t val = limbs[i];
            
            uint32_t new_limb = (uint32_t)(val >> bit_shift) | carry;
            carry = (uint32_t)(val << (32 - bit_shift));

            result.limbs[i - limb_shift] = new_limb;
        }
        
        result.is_negative = is_negative;
        result.trim_zeros();
        return result;
    }

    /**
     * Сдвиг числа влево на n бит (умножение на 2^n)
     * 
     * @param n_bits Количество бит для сдвига
     * @return Число типа BigNum
     */
    Bignum shift_left(int n_bits) const {
       if (n_bits == 0 || limbs.empty()) return *this;
       if (n_bits < 0) throw std::runtime_error("Отрицательный сдвиг");
  

        int limb_shift = n_bits / 32; 
        int bit_shift = n_bits % 32;  

        Bignum result;
        result.limbs.resize(limbs.size() + limb_shift + 1, 0);
        
        uint32_t carry = 0; 
        
        for (size_t i = 0; i < limbs.size(); ++i) {
            uint64_t val = (uint64_t)limbs[i] << bit_shift;
            
            result.limbs[i + limb_shift] = (uint32_t)val | carry;
            carry = (uint32_t)(val >> 32);
        }
        
        result.limbs[limbs.size() + limb_shift] = carry;
        
        result.is_negative = is_negative;
        result.trim_zeros();
        return result;
    }

    /**
     * @brief Бинарный алгоритм возведения в степень.
     * Алгоритм:
     * 
     * Задача - вычислить 11^7.
     * 
     * 1. Заводим переменную результата result = 1.
     * 
     * 2. Текущий показатель степени - нечётный (n = 7), умножаем результат на основание: result = result * 11.
     * 
     * 3. Возводим основание в квадрат: 11^2 = 121.
     * 
     * 4. Делим показатель степени на 2 нацело (n = n // 2 = 7 // 2 = 3).
     * 
     * 5. Текущий показатель степени - нечётный (n = 3), умножаем результат на основание: result = 11 * 121 = 1331.
     * 
     * 6. Возводим основание в квадрат: 121^2 = 14641.
     * 
     * 7. Делим показатель степени на 2 нацело (n = n // 2 = 3 // 2 = 1).
     * 
     * 8. Текущий показатель степени - нечётный (n = 1), умножаем результат на основание: result = 1331 * 14641 = 19487171.
     * 
     * 9. При делении показателя на 2 нацело получаем 0, следовательно алгоритм завершил свою работу.
     * 
     * @param exponent Показатель степени.
     * @return Возведённое в степень число.
     */
    Bignum pow(int exponent) const {
        if (exponent < 0) throw std::runtime_error("Exponent can't be negative!");
        if (exponent == 0) return Bignum(1);
        if (limbs.empty()) return Bignum(0);

        Bignum base = *this;
        Bignum result(1);
        
        while (exponent > 0) {
            if (exponent % 2 == 1) {
                result = result * base;
            }
            base = base * base;
            exponent /= 2;
        }
        return result;
    }
    
    Bignum abs() const {
        Bignum result = *this;
        result.is_negative = false;
        return result;
    }
    
    std::string to_string_debug() const {
        if (limbs.empty()) return "0";
        std::string s = (is_negative ? "-" : "");
        s += "Segments:" + std::to_string(limbs.size()) + "[...";
        s += std::to_string(limbs.back()) + "]";
        return s;
    }

    /**
     * Конвертация в double
     */
    double to_double_approx() const {
        if (limbs.empty()) {
            return 0.0;
        }

        int n = limbs.size();
        uint64_t high_bits = limbs[n - 1];
        uint64_t mid_bits = (n > 1) ? limbs[n - 2] : 0;
        
        double result = std::ldexp(static_cast<double>(high_bits), 32);
        result += static_cast<double>(mid_bits);
        
        int exp_adjust = (n - 2) * 32;
        result = std::ldexp(result, exp_adjust);

        return is_negative ? -result : result;
    }

    bool get_is_negative() const {
        return is_negative;
    }

    /**
     * Сохраняет число в бинарный поток в формате:
     * - Знак (1 байт).
     * - Количество сегментов (размер вектора, 4 байта).
     * - Данные (размер - количество сегментов x 4 байта).
     */
    void serialize(std::ofstream& out) const {
        unsigned char sign_byte = is_negative ? 1 : 0;
        out.write(reinterpret_cast<const char*>(&sign_byte), sizeof(unsigned char));

        uint32_t size = static_cast<uint32_t>(limbs.size());
        out.write(reinterpret_cast<const char*>(&size), sizeof(uint32_t));

        if (size > 0) {
            out.write(reinterpret_cast<const char*>(limbs.data()), size * sizeof(uint32_t));
        }
    }

    /**
     * Загрузка данных из бинарного потока.
     */
    void deserialize(std::ifstream& in) {
        unsigned char sign_byte;
        in.read(reinterpret_cast<char*>(&sign_byte), sizeof(unsigned char));
        is_negative = (sign_byte != 0);

        uint32_t size;
        in.read(reinterpret_cast<char*>(&size), sizeof(uint32_t));

        limbs.resize(size);
        if (size > 0) {
            in.read(reinterpret_cast<char*>(limbs.data()), size * sizeof(uint32_t));
        }
    }
};