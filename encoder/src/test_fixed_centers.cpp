// Test RBF fitting with fixed centers - compare with R
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <Eigen/Dense>
#include "rbf_fit.h"

int main() {
    // Read test signal from R
    std::ifstream signal_file("../test_output_r_quick/test_signal.csv");
    std::ifstream centers_file("../test_output_r_quick/fixed_centers.csv");
    
    if (!signal_file.is_open() || !centers_file.is_open()) {
        std::cerr << "Cannot open test files" << std::endl;
        return 1;
    }
    
    // Parse test signal (x, y)
    std::vector<double> x_vec, y_vec;
    std::string line;
    std::getline(signal_file, line); // skip header
    while (std::getline(signal_file, line)) {
        std::istringstream ss(line);
        std::string token;
        std::getline(ss, token, ',');
        double xv = std::stod(token);
        std::getline(ss, token, ',');
        double yv = std::stod(token);
        x_vec.push_back(xv);
        y_vec.push_back(yv);
    }
    
    // Parse fixed centers
    std::vector<double> centers_vec;
    std::getline(centers_file, line); // skip header
    while (std::getline(centers_file, line)) {
        if (!line.empty()) {
            centers_vec.push_back(std::stod(line));
        }
    }
    
    int N = x_vec.size();
    int K = centers_vec.size();
    std::cout << "Signal length: " << N << ", Centers: " << K << std::endl;
    
    // Convert to Eigen
    Eigen::VectorXd x(N), y(N), centers(K);
    for (int i = 0; i < N; ++i) { x(i) = x_vec[i]; y(i) = y_vec[i]; }
    for (int i = 0; i < K; ++i) { centers(i) = centers_vec[i]; }
    
    // Run optimize_sigma with fixed centers
    Eigen::VectorXd sigmas = optimize_sigma(x, y, centers, 30.0, 5.0, 60.0, 10);
    
    // Build G matrix and compute weights using pinv
    Eigen::MatrixXd G(N, K);
    for (int i = 0; i < K; ++i) {
        G.col(i) = rbf_kernel(x, centers(i), sigmas(i));
    }
    
    // Use SVD-based pinv (same as in rbf_fit.cpp)
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(G, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd s = svd.singularValues();
    double tol = std::max(G.rows(), G.cols()) * s(0) * std::numeric_limits<double>::epsilon();
    Eigen::VectorXd s_inv(s.size());
    for (int i = 0; i < s.size(); ++i) {
        s_inv(i) = (s(i) > tol) ? (1.0 / s(i)) : 0.0;
    }
    Eigen::MatrixXd G_pinv = svd.matrixV() * s_inv.asDiagonal() * svd.matrixU().transpose();
    Eigen::VectorXd weights = G_pinv * y;
    
    // Print results
    std::cout << std::setprecision(10);
    std::cout << "\nC++ Results:" << std::endl;
    std::cout << "Weights (first 5):";
    for (int i = 0; i < 5 && i < K; ++i) std::cout << " " << weights(i);
    std::cout << std::endl;
    std::cout << "Centers (first 5):";
    for (int i = 0; i < 5 && i < K; ++i) std::cout << " " << centers(i);
    std::cout << std::endl;
    std::cout << "Sigmas (first 5):";
    for (int i = 0; i < 5 && i < K; ++i) std::cout << " " << sigmas(i);
    std::cout << std::endl;
    
    // Read R results and compare
    std::ifstream r_file("../test_output_r_quick/fixed_centers_result.csv");
    if (r_file.is_open()) {
        std::getline(r_file, line); // skip header
        std::vector<double> r_weights, r_centers, r_sigmas;
        while (std::getline(r_file, line)) {
            std::istringstream ss(line);
            std::string token;
            std::getline(ss, token, ','); r_weights.push_back(std::stod(token));
            std::getline(ss, token, ','); r_centers.push_back(std::stod(token));
            std::getline(ss, token, ','); r_sigmas.push_back(std::stod(token));
        }
        
        // Compute MSE
        double w_mse = 0, c_mse = 0, s_mse = 0;
        int n = std::min((int)r_weights.size(), K);
        for (int i = 0; i < n; ++i) {
            w_mse += (weights(i) - r_weights[i]) * (weights(i) - r_weights[i]);
            c_mse += (centers(i) - r_centers[i]) * (centers(i) - r_centers[i]);
            s_mse += (sigmas(i) - r_sigmas[i]) * (sigmas(i) - r_sigmas[i]);
        }
        w_mse /= n; c_mse /= n; s_mse /= n;
        
        std::cout << "\n=== MSE Comparison (C++ vs R, fixed centers) ===" << std::endl;
        std::cout << "Weights MSE: " << w_mse << std::endl;
        std::cout << "Centers MSE: " << c_mse << std::endl;
        std::cout << "Sigmas MSE:  " << s_mse << std::endl;
        
        // Relative weight error
        double w_norm = 0, w_diff = 0;
        for (int i = 0; i < n; ++i) {
            w_norm += r_weights[i] * r_weights[i];
            w_diff += (weights(i) - r_weights[i]) * (weights(i) - r_weights[i]);
        }
        std::cout << "Relative weight error: " << std::sqrt(w_diff / w_norm) << std::endl;
    }
    
    return 0;
}
