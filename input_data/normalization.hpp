#ifndef NEURAL_NETWORK_NORMALIZATION_HPP
#define NEURAL_NETWORK_NORMALIZATION_HPP

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp> // НОВОЕ
#include <vector>
#include <stdexcept>
#include <iostream>
#include <limits>
#include <cmath>
#include "../../Interval_arithmetic/IntervalArithmetic/IntervalArithmetic/include/interval/interval.hpp"
#include "../../Interval_arithmetic/IntervalArithmetic/IntervalArithmetic/include/interval/operations/basic_operations.hpp"

// ИЗМЕНЕНО: Добавляем 'default_policies<double>' для ясности
using IntervalD = interval_arithmetic::interval<double, interval_arithmetic::default_policies<double>>;

namespace neural_network {

// НОВОЕ: Добавляем 'inline'
inline std::vector<double> flatten_and_normalize_image(const cv::Mat& img) {
    if (img.empty()) {
        throw std::runtime_error("Image is empty");
    }

    std::vector<double> flat_vector;
    flat_vector.reserve(img.rows * img.cols);

    for (int r = 0; r < img.rows; ++r) {
        for (int c = 0; c < img.cols; ++c) {
            flat_vector.push_back(static_cast<double>(img.at<uchar>(r, c)) / 255.0);
        }
    }
    return flat_vector;
}

// НОВОЕ: Функция для изменения размера изображения
inline cv::Mat resize_image(const cv::Mat& img, const cv::Size& size = cv::Size(28, 28)) {
    if (img.empty()) {
        throw std::runtime_error("Cannot resize empty image");
    }
    cv::Mat resized_img;
    // Используем INTER_AREA для уменьшения, INTER_CUBIC для увеличения
    int interpolation = (img.cols > size.width || img.rows > size.height) ? cv::INTER_AREA : cv::INTER_CUBIC;
    cv::resize(img, resized_img, size, 0, 0, interpolation);
    return resized_img;
}

// НОВОЕ: Функция, объединяющая изменение размера, выравнивание и нормализацию
inline std::vector<double> resize_flatten_normalize(const cv::Mat& img, const cv::Size& size = cv::Size(28, 28)) {
     cv::Mat resized = resize_image(img, size);
     return flatten_and_normalize_image(resized);
}


// ИЗМЕНЕНО: Используем явный тип IntervalD
inline cv::Mat vector_to_image(const std::vector<IntervalD>& intervals, int rows, int cols) {
    if (intervals.size() != static_cast<size_t>(rows * cols)) {
        throw std::runtime_error("Vector size isn't compatile with image size (rows*cols).");
    }

    cv::Mat img(rows, cols, CV_8U);
    size_t i = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            // Берем среднюю точку интервала для визуализации
            double mid = (intervals[i].effective_lower() + intervals[i].effective_upper()) / 2.0;
            
            double pixel_val = mid * 255.0;

            // Ограничиваем значения диапазоном [0, 255]
            if (pixel_val > 255.0) pixel_val = 255.0;
            if (pixel_val < 0.0) pixel_val = 0.0;

            img.at<uchar>(r, c) = static_cast<uchar>(pixel_val);
            i++;
        }
    }
    return img;
}

// НОВОЕ: Добавляем 'inline'
inline bool save_matrix_as_image(const cv::Mat& matrix, const std::string& filename) {
    if (matrix.empty()) {
        std::cerr << "Error: matrix for saving is empty." << std::endl;
        return false;
    }
    bool success = cv::imwrite(filename, matrix);
    if (!success) {
        std::cerr << "Can't save an image: " << filename << std::endl;
    }
    return success;
}
}

#endif