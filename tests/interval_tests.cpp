#include <gtest/gtest.h>
#include "../core/interval/Interval.hpp"
#include <vector>
#include <algorithm>

// Базовая арифметика простых интервалов
TEST(IntervalTest, HeteroIntervalArithmetic) {
    // [1, 2] + [3, 4] = [4, 6]
    HeteroInterval a(DyadicRational(1), DyadicRational(2));
    HeteroInterval b(DyadicRational(3), DyadicRational(4));
    HeteroInterval sum = a + b;

    EXPECT_EQ(sum.l, DyadicRational(4));
    EXPECT_EQ(sum.u, DyadicRational(6));

    // [1, 2] * [-2, 3] = [min(-2, 3, -4, 6), max(-2, 3, -4, 6)] = [-4, 6]
    HeteroInterval c(DyadicRational(-2), DyadicRational(3));
    HeteroInterval prod = a * c;

    EXPECT_EQ(prod.l, DyadicRational(-4));
    EXPECT_EQ(prod.u, DyadicRational(6));
}

// Тест отслеживания индексов при бинарных операциях (Сложение)
TEST(IntervalTest, MultiIntervalAdditionLineage) {
    // Интервал A имеет 2 подинтервала:
    // idx 0: [0, 1]
    // idx 1: [10, 11]
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(0), DyadicRational(1));
    A.sub_intervals.emplace_back(DyadicRational(10), DyadicRational(11));

    // Интервал B имеет 1 подинтервал:
    // idx 0: [5, 5]
    MultiHInterval B(DyadicRational(5), DyadicRational(5));

    MultiHInterval C = A + B;

    ASSERT_EQ(C.sub_intervals.size(), 2);
    ASSERT_EQ(C.lineage.size(), 2);

    // C[0] = A[0] + B[0] = [0 + 5, 1 + 5] = [5, 6]
    EXPECT_EQ(C.sub_intervals[0].l, DyadicRational(5));
    EXPECT_EQ(C.sub_intervals[0].u, DyadicRational(6));
    
    // C[1] = A[1] + B[0] = [10 + 5, 11 + 5] = [15, 16]
    EXPECT_EQ(C.sub_intervals[1].l, DyadicRational(15));
    EXPECT_EQ(C.sub_intervals[1].u, DyadicRational(16));

    // C[0] должен ссылаться на A[0] и B[0] -> {0, 0}
    std::vector<size_t> expected_lin_0 = {0, 0};
    EXPECT_EQ(C.lineage[0], expected_lin_0);

    // C[1] должен ссылаться на A[1] и B[0] -> {1, 0}
    std::vector<size_t> expected_lin_1 = {1, 0};
    EXPECT_EQ(C.lineage[1], expected_lin_1);
}

// Тест отслеживания индексов при умножении
TEST(IntervalTest, MultiIntervalMultiplicationLineage) {
    // A: {[1, 2] (idx0), [3, 4] (idx1)}
    MultiHInterval A;
    A.sub_intervals.emplace_back(DyadicRational(1), DyadicRational(2));
    A.sub_intervals.emplace_back(DyadicRational(3), DyadicRational(4));

    // B: {[10, 10] (idx0), [20, 20] (idx1)}
    MultiHInterval B;
    B.sub_intervals.emplace_back(DyadicRational(10), DyadicRational(10));
    B.sub_intervals.emplace_back(DyadicRational(20), DyadicRational(20));


    MultiHInterval C = A * B;
    ASSERT_EQ(C.sub_intervals.size(), 4);

    // A[1] * B[0] -> [3, 4] * [10, 10] = [30, 40]
    // В цикле это будет индекс 2 (i=1, j=0)
    EXPECT_EQ(C.sub_intervals[2].l, DyadicRational(30));
    EXPECT_EQ(C.sub_intervals[2].u, DyadicRational(40));

    // C[2] должен ссылаться на A[1] и B[0]
    std::vector<size_t> expected_lin_2 = {1, 0};
    EXPECT_EQ(C.lineage[2], expected_lin_2);
}

// Тест слияния
TEST(IntervalTest, FusionLineageTracking) {
    MultiHInterval A;
    // idx 0: [0, 5]
    A.sub_intervals.emplace_back(DyadicRational(0), DyadicRational(5)); 
    // idx 1: [3, 8]
    A.sub_intervals.emplace_back(DyadicRational(3), DyadicRational(8)); 
    // idx 2: [12, 15]
    A.sub_intervals.emplace_back(DyadicRational(12), DyadicRational(15)); 

    // Слияние (strict=false, слияние касающихся/пересекающихся)
    MultiHInterval fused = A.fusion(false);

    // Ожидаемый выход: [0, 8] и [12, 15]
    ASSERT_EQ(fused.sub_intervals.size(), 2);

    EXPECT_EQ(fused.sub_intervals[0].l, DyadicRational(0));
    EXPECT_EQ(fused.sub_intervals[0].u, DyadicRational(8));
    
    // Родословная должна содержать индексы {0, 1} (так как оба участвовали в слиянии)
    std::vector<size_t> expected_0 = {0, 1};
    EXPECT_EQ(fused.lineage[0], expected_0);

    EXPECT_EQ(fused.sub_intervals[1].l, DyadicRational(12));
    EXPECT_EQ(fused.sub_intervals[1].u, DyadicRational(15));
    
    // Родословная должна содержать только {2}
    std::vector<size_t> expected_1 = {2};
    EXPECT_EQ(fused.lineage[1], expected_1);
}

// Тест разбиения
TEST(IntervalTest, FissionLineageTracking) {
    // idx 0: [0, 2]
    MultiHInterval A(DyadicRational(0), DyadicRational(2)); 
    
    // Разбиение на 2 части
    MultiHInterval split = A.fission(DyadicRational(2));

    ASSERT_EQ(split.sub_intervals.size(), 2);

    // Часть 1: [0, 1]
    EXPECT_EQ(split.sub_intervals[0].l, DyadicRational(0));
    EXPECT_EQ(split.sub_intervals[0].u, DyadicRational(1));
    // Родословная: {0}
    std::vector<size_t> exp = {0};
    EXPECT_EQ(split.lineage[0], exp);

    // Часть 2: [1, 2]
    EXPECT_EQ(split.sub_intervals[1].l, DyadicRational(1));
    EXPECT_EQ(split.sub_intervals[1].u, DyadicRational(2));
    // Родословная: {0} (тот же родитель)
    EXPECT_EQ(split.lineage[1], exp);
}