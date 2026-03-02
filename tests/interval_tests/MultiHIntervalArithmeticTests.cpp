#include <gtest/gtest.h>
#include "../../core/interval/Interval.hpp" 

// Сложение
TEST(MultiIntervalTest, Addition) {
    // A: {[0, 1], [10, 11]}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(0), DyadicRational(1));
    A.sub_intervals.emplace_back(DyadicRational(10), DyadicRational(11));

    // B: {[5, 5]}
    MultiHInterval B(DyadicRational(5), DyadicRational(5));

    MultiHInterval C = A + B;
    ASSERT_EQ(C.sub_intervals.size(), 2);
    
    // C[0] = A[0] + B[0] = [0 + 5, 1 + 5] = [5, 6]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(5));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(6));
    
    // C[1] = A[1] + B[0] = [10 + 5, 11 + 5] = [15, 16]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(15));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(16));
}

// Вычитание
TEST(MultiIntervalTest, Subtraction) {
    // A: {[10, 20]}
    MultiHInterval A(DyadicRational(10), DyadicRational(20));

    // B: {[1, 2], [5, 6]}
    MultiHInterval B;
    B.sub_intervals.emplace_back(DyadicRational(1), DyadicRational(2));
    B.sub_intervals.emplace_back(DyadicRational(5), DyadicRational(6));

    MultiHInterval C = A - B;
    ASSERT_EQ(C.sub_intervals.size(), 2);

    // C[0] = A[0] - B[0] = [10 - 2, 20 - 1] = [8, 19]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(8));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(19));

    // C[1] = A[0] - B[1] = [10 - 6, 20 - 5] = [4, 15]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(4));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(15));
}

// Умножение
TEST(MultiIntervalTest, Multiplication) {
    // A: {[1, 2], [3, 4]}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(1), DyadicRational(2));
    A.sub_intervals.emplace_back(DyadicRational(3), DyadicRational(4));

    // B: {[10, 10], [20, 20]}
    MultiHInterval B;
    B.sub_intervals.emplace_back(DyadicRational(10), DyadicRational(10));
    B.sub_intervals.emplace_back(DyadicRational(20), DyadicRational(20));

    MultiHInterval C = A * B;
    ASSERT_EQ(C.sub_intervals.size(), 4);

    // Порядок вложенных циклов: i (по A), j (по B)
    // idx 0: A[0] * B[0] = [1, 2] * [10, 10] = [10, 20]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(10));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(20));

    // idx 1: A[0] * B[1] = [1, 2] * [20, 20] = [20, 40]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(20));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(40));

    // idx 2: A[1] * B[0] = [3, 4] * [10, 10] = [30, 40]
    EXPECT_EQ(C.sub_intervals[2].l, DyadicRational(30));
    EXPECT_EQ(C.sub_intervals[2].u, DyadicRational(40));
    
    // idx 3: A[1] * B[1] = [3, 4] * [20, 20] = [60, 80]
    EXPECT_EQ(C.sub_intervals[3].l, DyadicRational(60));
    EXPECT_EQ(C.sub_intervals[3].u, DyadicRational(80));
}

// Деление
TEST(MultiIntervalTest, Division) {
    // A: {[10, 20]}
    MultiHInterval A(DyadicRational(10), DyadicRational(20));

    // B: {[2, 2], [4, 4]}
    MultiHInterval B;
    B.sub_intervals.emplace_back(DyadicRational(2), DyadicRational(2));
    B.sub_intervals.emplace_back(DyadicRational(4), DyadicRational(4));

    MultiHInterval C = A / B;
    ASSERT_EQ(C.sub_intervals.size(), 2);

    // C[0] = A[0] / B[0] = [10 / 2, 20 / 2] = [5, 10]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(5));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(10));

    // C[1] = A[0] / B[1] = [10 / 4, 20 / 4] = [2.5, 5]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(5, 1));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(5));
}

// Покомпонентное вычитание (Paired Subtraction)
TEST(MultiIntervalTest, PairedSubtraction) {
    // A: {[10, 12], [20, 22]}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(10), DyadicRational(12));
    A.sub_intervals.emplace_back(DyadicRational(20), DyadicRational(22));

    // B: {[1, 2], [5, 6]}
    MultiHInterval B;
    B.sub_intervals.emplace_back(DyadicRational(1), DyadicRational(2));
    B.sub_intervals.emplace_back(DyadicRational(5), DyadicRational(6));

    // Операция выполняется только если размеры совпадают
    MultiHInterval C = A.paired_sub(B);
    
    ASSERT_EQ(C.sub_intervals.size(), 2);

    // idx 0: A[0] - B[0] = [10 - 2, 12 - 1] = [8, 11]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(8));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(11));

    // idx 1: A[1] - B[1] = [20 - 6, 22 - 5] = [14, 17]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(14));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(17));
}

// Возведение в степень
TEST(MultiIntervalTest, Power) {
    // A: {[1, 2], [-2, 2]}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(1), DyadicRational(2));
    A.sub_intervals.emplace_back(DyadicRational(-2), DyadicRational(2));

    MultiHInterval C = A.pow(2);
    ASSERT_EQ(C.sub_intervals.size(), 2);

    // [1, 2] ^ 2 = [1, 4]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(1));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(4));

    // [-2, 2] ^ 2 = [0, 4]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(0));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(4));
}

// Нестрогое слияние (Fusion). Слияние всех пересекающихся или касающихся интервалов.
TEST(MultiIntervalTest, FusionNonStrict) {
    // A: {[0, 5], [4, 8], [9, 10]}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(0), DyadicRational(5));
    A.sub_intervals.emplace_back(DyadicRational(4), DyadicRational(8));
    A.sub_intervals.emplace_back(DyadicRational(9), DyadicRational(10));

    MultiHInterval F = A.fusion();

    ASSERT_EQ(F.sub_intervals.size(), 2);
    
    // Слияние: [0, 5] и [4, 8] -> [0, 8]
    EXPECT_EQ(F.sub_intervals[0].l, DyadicRational(0));
    EXPECT_EQ(F.sub_intervals[0].u, DyadicRational(8));

    // [9, 10]
    EXPECT_EQ(F.sub_intervals[1].l, DyadicRational(9));
    EXPECT_EQ(F.sub_intervals[1].u, DyadicRational(10));
}

// Строгое слияние. Слияние только перекрывающихся интервалов.
TEST(MultiIntervalTest, FusionStrict) {
    // A: {[0, 10], [2, 5], [9, 12]}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(0), DyadicRational(10));
    A.sub_intervals.emplace_back(DyadicRational(2), DyadicRational(5));
    A.sub_intervals.emplace_back(DyadicRational(9), DyadicRational(12));

    MultiHInterval F = A.fusion();

    ASSERT_EQ(F.sub_intervals.size(), 2);

    // [0, 10] поглощает [2, 5] -> остается [0, 10]
    // [9, 12] не поглощается и не поглощает [0, 10], остается отдельно.
    // Результат: [0, 10] и [9, 12].
    EXPECT_EQ(F.sub_intervals[0].l, DyadicRational(0));
    EXPECT_EQ(F.sub_intervals[0].u, DyadicRational(10));

    EXPECT_EQ(F.sub_intervals[1].l, DyadicRational(9));
    EXPECT_EQ(F.sub_intervals[1].u, DyadicRational(12));
}

// Разбиение (Fission)
TEST(MultiIntervalTest, FissionClosedInterval) {
    // A: {[0, 4]}
    MultiHInterval A(DyadicRational(0), DyadicRational(4));
    
    // Разбиение на 4 части.
    // {[0, 4]} -> {[0, 1), [1, 2), [2, 3), [3, 4]}
    MultiHInterval split = A.fission(DyadicRational(4));

    ASSERT_EQ(split.sub_intervals.size(), 4);
    
    // [0, 1)
    EXPECT_EQ(split.sub_intervals[0].l, DyadicRational(0));
    EXPECT_EQ(split.sub_intervals[0].u, DyadicRational(1));
    EXPECT_TRUE(split.sub_intervals[0].lb);  // [ (закрытая граница)
    EXPECT_FALSE(split.sub_intervals[0].ub); // ) (открытая граница)

    // [1, 2)
    EXPECT_EQ(split.sub_intervals[1].l, DyadicRational(1));
    EXPECT_EQ(split.sub_intervals[1].u, DyadicRational(2));
    EXPECT_TRUE(split.sub_intervals[1].lb);  // [ (закрытая граница)
    EXPECT_FALSE(split.sub_intervals[1].ub); // ) (открытая граница)

    // [2, 3)
    EXPECT_EQ(split.sub_intervals[2].l, DyadicRational(2));
    EXPECT_EQ(split.sub_intervals[2].u, DyadicRational(3));
    EXPECT_TRUE(split.sub_intervals[2].lb);  // [ (закрытая граница)
    EXPECT_FALSE(split.sub_intervals[2].ub); // ) (открытая граница)

    // [3, 4]
    EXPECT_EQ(split.sub_intervals[3].l, DyadicRational(3));
    EXPECT_EQ(split.sub_intervals[3].u, DyadicRational(4));
    EXPECT_TRUE(split.sub_intervals[3].lb); // [ (закрытая граница)
    EXPECT_TRUE(split.sub_intervals[3].ub); // ] (закрытая граница)
}