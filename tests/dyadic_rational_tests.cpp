#include <gtest/gtest.h>
#include "../dyadic_rational/DyadicRational.hpp"

TEST(DyadicRationalTest, HandlesNonNormalizedEquality) {
    // Число 123 / 2^16
    DyadicRational a(123, 16);

    // Число 492 / 2^18 - математически равно числу a, однако не нормализовано
    DyadicRational b;
    b.k = Bignum(492);
    b.p = 18;

    std::cout << "First number: " << a.to_string_debug() << std::endl;
    std::cout << "Second number: " << b.to_string_debug() << std::endl;

    EXPECT_EQ(a, b);
    
    EXPECT_FALSE(a != b);
}

TEST(DyadicRationalTest, AdditionAndSubstraction) {
    // 1/2 + 1/4 = 3/4
    DyadicRational a(1, 1);
    DyadicRational b(1, 2);

    DyadicRational sum = a + b;
    DyadicRational expected_sum(3, 2);

    std::cout << "Sum: " << sum.to_string_debug() << std::endl;
    EXPECT_EQ(sum, expected_sum);

    // 1/4 - 3/4 = -1/2
    DyadicRational c(1, 2);
    DyadicRational d(3, 2);
    
    DyadicRational diff = c - d;
    DyadicRational expected_diff(-1, 1);

    std::cout << "Diff: " << diff.to_string_debug() << std::endl;
    EXPECT_EQ(diff, expected_diff);
}

TEST(DyadicRationalTest, Multiplication) {
    // 3/4 * 2/8 = 6/32 = 3/16
    DyadicRational a(3, 2); 
    DyadicRational b(2, 3);
    
    DyadicRational prod = a * b;
    
    DyadicRational expected_prod(3, 4);

    std::cout << "Prod: " << prod.to_string_debug() << std::endl;
    EXPECT_EQ(prod, expected_prod);

    // 3/4 * (-1) = -3/4
    DyadicRational neg(-1, 0);
    EXPECT_EQ(a * neg, -a);
}

TEST(DyadicRationalTest, DivisionWithRounding) {
    // 2/3 = 0.666...
    // (2 * 2^4)/3 = 32/3 = 10 (остаток 2).
    // Остаток 2 >= 3/2 (половина знаменателя) -> Округляем вверх -> 11.
    // Результат: 11/16 = 0.6875
    
    DyadicRational num1(2, 0);
    DyadicRational den1(3, 0);
    
    DyadicRational res1 = num1.division(den1);
    DyadicRational expected1(2863311531LL, 32);

    std::cout << "2/3 (prec 32): " << res1.to_string_debug() << std::endl;
    EXPECT_EQ(res1, expected1);

    // 1/3 = 0.333...
    // (1 * 2^4)/3 = 16/3 = 5 (остаток 1).
    // Остаток 1 < 3/2 (половина знаменателя) -> Округляем вниз -> 5.
    // Результат: 5/16 = 0.3125
    
    DyadicRational num2(1, 0);
    DyadicRational res2 = num2.division(den1);
    DyadicRational expected2(1431655765LL, 32);

    std::cout << "1/3 (prec 32): " << res2.to_string_debug() << std::endl;
    EXPECT_EQ(res2, expected2);
    
    DyadicRational num_neg(-2, 0);
    DyadicRational res_neg = num_neg.division(den1);
    DyadicRational expected_neg(-2863311531LL, 32); // -11 / 16

    EXPECT_EQ(res_neg, expected_neg);

    DyadicRational res3 = num2.division(num1);
    DyadicRational expected3(1, 1);

    EXPECT_EQ(res3, expected3);
}

TEST(DyadicRationalTest, PrecisionLimitWarning) {
    // 1 / 2^50.
    DyadicRational a(1, 50);

    // Проверяем показателя степени
    ASSERT_EQ(a.p, 50);

    // Лимит на число бит
    int64_t max_p = 32;

    // В консоли ожидается: [WARNING] DyadicRational precision limit exceeded!
    a.limit_precision(max_p);

    // Проверка, что точность была обрезана
    EXPECT_LE(a.p, max_p);

    /**
     * Проверка значения k.
     * Исходное k=1. Сдвиг вправо на (50 - 32) = 18 бит.
     * 1 >> 18 = 0.
     * После этого вызывается normalize(), который устанавливает p в 0, если k = 0.
     * Проверка, что показатель степени стал нулём.
     */
    EXPECT_EQ(a.k, Bignum(0));
}