include(GoogleTest)

add_executable(dyadic_tests dyadic_rational_tests.cpp)

target_include_directories(dyadic_tests PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/dyadic_rational
    ${CMAKE_SOURCE_DIR}/dyadic_rational/BigNum
)

target_link_libraries(dyadic_tests PRIVATE gtest_main)

gtest_discover_tests(dyadic_tests)

add_executable(interval_tests 
    interval_tests/HeteroIntervalArithmeticTests.cpp
    interval_tests/MultiHIntervalArithmeticTests.cpp
    interval_tests/IntervalLineageTests.cpp
)

target_include_directories(interval_tests PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/dyadic_rational
    ${CMAKE_SOURCE_DIR}/dyadic_rational/BigNum
    ${CMAKE_SOURCE_DIR}/core
)

target_link_libraries(interval_tests PRIVATE gtest_main)
gtest_discover_tests(interval_tests)
