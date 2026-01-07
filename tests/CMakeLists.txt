add_executable(unit_tests dyadic_rational_tests.cpp)
add_executable(unit_tests2 interval_tests.cpp)

target_include_directories(unit_tests PRIVATE 
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/dyadic_rational
    ${CMAKE_SOURCE_DIR}/dyadic_rational/BigNum
)

target_link_libraries(unit_tests PRIVATE 
    GTest::gtest_main
)

target_link_libraries(unit_tests2 PRIVATE 
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(unit_tests)