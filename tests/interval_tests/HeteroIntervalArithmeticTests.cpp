#include <gtest/gtest.h>
#include "../../core/interval/Interval.hpp" 

// Сложение и вычитание
TEST(HeteroIntervalTest, AddSub) {
    HeteroInterval a(DyadicRational(1), DyadicRational(2));
    HeteroInterval b(DyadicRational(3), DyadicRational(4));
    
    // [1, 2] + [3, 4] = [4, 6]
    HeteroInterval sum = a + b;
    EXPECT_EQ(sum.l, DyadicRational(4));
    EXPECT_EQ(sum.u, DyadicRational(6));

    // [1, 2] - [3, 4] = [1 - 4, 2 - 3] = [-3, -1]
    HeteroInterval diff = a - b;
    EXPECT_EQ(diff.l, DyadicRational(-3));
    EXPECT_EQ(diff.u, DyadicRational(-1));
}

// Умножение
TEST(HeteroIntervalTest, MultiplicationCases) {
    // Случай 1: (+, +) * (+, +) -> [2, 3] * [4, 5] = [8, 15]
    HeteroInterval pos1(DyadicRational(2), DyadicRational(3));
    HeteroInterval pos2(DyadicRational(4), DyadicRational(5));
    HeteroInterval res1 = pos1 * pos2;
    EXPECT_EQ(res1.l, DyadicRational(8));
    EXPECT_EQ(res1.u, DyadicRational(15));

    // Случай 2: (+, +) * (-, -) -> [2, 3] * [-5, -4] = [-15, -8]
    HeteroInterval neg1(DyadicRational(-5), DyadicRational(-4));
    HeteroInterval res2 = pos1 * neg1;
    EXPECT_EQ(res2.l, DyadicRational(-15));
    EXPECT_EQ(res2.u, DyadicRational(-8));

    // Случай 3: (-, -) * (-, -) -> [-3, -2] * [-5, -4] = [8, 15]
    HeteroInterval neg2(DyadicRational(-3), DyadicRational(-2));
    HeteroInterval res3 = neg2 * neg1;
    EXPECT_EQ(res3.l, DyadicRational(8));
    EXPECT_EQ(res3.u, DyadicRational(15));

    // Случай 4: [-2, 3] * [-4, 5] = [-12, 15]
    HeteroInterval mixed1(DyadicRational(-2), DyadicRational(3));
    HeteroInterval mixed2(DyadicRational(-4), DyadicRational(5));
    HeteroInterval res4 = mixed1 * mixed2;
    EXPECT_EQ(res4.l, DyadicRational(-12));
    EXPECT_EQ(res4.u, DyadicRational(15));
}

// Деление
TEST(HeteroIntervalTest, DivisionCases) {
    // Случай 1: [4, 8] / [2, 4] = [4 / 4, 8 / 2] = [1, 4]
    HeteroInterval num(DyadicRational(4), DyadicRational(8));
    HeteroInterval den(DyadicRational(2), DyadicRational(4));
    
    HeteroInterval res = num / den;
    EXPECT_EQ(res.l, DyadicRational(1));
    EXPECT_EQ(res.u, DyadicRational(4));

    // Случай 2: [4, 8] / [0, 0]. Результат - ошибка исполнения. Операция деления на интервал, содержащий ноль, не определена.
    HeteroInterval zero(DyadicRational(0), DyadicRational(0));
    EXPECT_THROW({ num / zero; }, std::runtime_error);

    // Случай 3: [4, 8] / [-1, 1]. Результат - ошибка исполнения. Операция деления на интервал, содержащий ноль, не определена.
    HeteroInterval spanning_zero(DyadicRational(-1), DyadicRational(1));
    EXPECT_THROW({ num / spanning_zero; }, std::runtime_error);

    // Случай 4: [4, 8] / [0, 5].  Результат - ошибка исполнения. Операция деления на интервал, содержащий ноль, не определена.
    HeteroInterval touching_zero(DyadicRational(0), DyadicRational(5));
    EXPECT_THROW({ num / touching_zero; }, std::runtime_error);
}

// Возведение в степень
TEST(HeteroIntervalTest, PowerCases) {
    // Нулевая степень: [a, b] ^ 0 = [1, 1]
    HeteroInterval base1(DyadicRational(-5), DyadicRational(10));
    HeteroInterval res1 = base1.pow(0);
    EXPECT_EQ(res1.l, DyadicRational(1));
    EXPECT_EQ(res1.u, DyadicRational(1));

    // Нечетная степень: [-2, 3] ^ 3 = [-8, 27]
    HeteroInterval base2(DyadicRational(-2), DyadicRational(3));
    HeteroInterval res2 = base2.pow(3);
    EXPECT_EQ(res2.l, DyadicRational(-8));
    EXPECT_EQ(res2.u, DyadicRational(27));

    // Четная степень (k = 2), Положительный интервал: [2, 3] ^ 2 = [4, 9]
    HeteroInterval base3(DyadicRational(2), DyadicRational(3));
    HeteroInterval res3 = base3.pow(2);
    EXPECT_EQ(res3.l, DyadicRational(4));
    EXPECT_EQ(res3.u, DyadicRational(9));

    // Четная степень (k = 2), Отрицательный интервал: [-3, -2] ^ 2 = [4, 9] 
    // Границы меняются местами: (-2) ^ 2 = 4 становится нижней, (-3) ^ 2 = 9 верхней
    HeteroInterval base4(DyadicRational(-3), DyadicRational(-2));
    HeteroInterval res4 = base4.pow(2);
    EXPECT_EQ(res4.l, DyadicRational(4));
    EXPECT_EQ(res4.u, DyadicRational(9));

    // Четная степень (k = 2), Интервал содержит ноль: [-2, 3] ^ 2
    // Нижняя граница равна 0.
    // Верхяя граница равна: max((-2) ^ 2, 3 ^ 2) = max(4, 9) = 9.
    // Результат [0, 9]
    HeteroInterval base5(DyadicRational(-2), DyadicRational(3));
    HeteroInterval res5 = base5.pow(2);
    EXPECT_EQ(res5.l, DyadicRational(0));
    EXPECT_EQ(res5.u, DyadicRational(9));
    
    // Четная степень (k = 2), Интервал содержит ноль: [-5, 2] ^ 2 
    // Нижняя граница равна 0.
    // Верхняя граница равна: max((-5) ^ 2, 2 ^ 2) = max(25, 4) = 25.
    // Результат [0, 25]
    HeteroInterval base6(DyadicRational(-5), DyadicRational(2));
    HeteroInterval res6 = base6.pow(2);
    EXPECT_EQ(res6.l, DyadicRational(0));
    EXPECT_EQ(res6.u, DyadicRational(25));
}