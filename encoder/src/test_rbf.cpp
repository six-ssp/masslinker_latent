#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <Eigen/Dense>
#include "rbf_fit.h"

// Read CSV file with x,y columns
bool read_test_data(const std::string& filename, Eigen::VectorXd& x, Eigen::VectorXd& y) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open " << filename << std::endl;
        return false;
    }
    
    std::vector<double> x_vals, y_vals;
    std::string line;
    bool first_line = true;
    
    while (std::getline(file, line)) {
        if (first_line) {
            first_line = false;
            // Skip header
            if (line.find("x") != std::string::npos) continue;
        }
        
        std::stringstream ss(line);
        std::string x_str, y_str;
        if (std::getline(ss, x_str, ',') && std::getline(ss, y_str, ',')) {
            try {
                x_vals.push_back(std::stod(x_str));
                y_vals.push_back(std::stod(y_str));
            } catch (...) {
                // Skip invalid lines
            }
        }
    }
    
    x.resize(x_vals.size());
    y.resize(y_vals.size());
    for (size_t i = 0; i < x_vals.size(); ++i) {
        x(i) = x_vals[i];
        y(i) = y_vals[i];
    }
    
    return true;
}

// Read R results CSV
bool read_r_results(const std::string& filename, Eigen::VectorXd& weights, 
                    Eigen::VectorXd& centers, Eigen::VectorXd& sigma) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open " << filename << std::endl;
        return false;
    }
    
    std::vector<double> w_vals, c_vals, s_vals;
    std::string line;
    bool first_line = true;
    
    while (std::getline(file, line)) {
        if (first_line) {
            first_line = false;
            if (line.find("weights") != std::string::npos) continue;
        }
        
        std::stringstream ss(line);
        std::string w_str, c_str, s_str;
        if (std::getline(ss, w_str, ',') && std::getline(ss, c_str, ',') && std::getline(ss, s_str, ',')) {
            try {
                w_vals.push_back(std::stod(w_str));
                c_vals.push_back(std::stod(c_str));
                s_vals.push_back(std::stod(s_str));
            } catch (...) {
                // Skip invalid lines
            }
        }
    }
    
    weights.resize(w_vals.size());
    centers.resize(c_vals.size());
    sigma.resize(s_vals.size());
    for (size_t i = 0; i < w_vals.size(); ++i) {
        weights(i) = w_vals[i];
        centers(i) = c_vals[i];
        sigma(i) = s_vals[i];
    }
    
    return true;
}

int main() {
    std::cout << "=== RBF Fitting Evaluation ===" << std::endl;
    
    // Read test data
    Eigen::VectorXd x, y;
    if (!read_test_data("test_data.csv", x, y)) {
        return 1;
    }
    std::cout << "Loaded " << x.size() << " data points" << std::endl;
    
    // Run C++ RBF fitting
    std::cout << "\nRunning C++ RBF fitting..." << std::endl;
    RBFModel model = rbf_fit(x, y, 20, 30.0, 5.0, 60.0, 10);
    
    std::cout << "C++ result:" << std::endl;
    std::cout << "  Centers (first 5): " << model.centers.head(5).transpose() << std::endl;
    std::cout << "  Weights (first 5): " << model.weights.head(5).transpose() << std::endl;
    std::cout << "  Sigmas (first 5): " << model.sigma.head(5).transpose() << std::endl;
    
    // Predict using C++ model
    Eigen::VectorXd y_pred_cpp = rbf_predict(model, x);
    
    // Compute C++ MSE
    double mse_cpp = (y - y_pred_cpp).squaredNorm() / y.size();
    std::cout << "\nC++ MSE: " << mse_cpp << std::endl;
    
    // Read R results and compare
    Eigen::VectorXd r_weights, r_centers, r_sigma;
    if (read_r_results("r_results.csv", r_weights, r_centers, r_sigma)) {
        std::cout << "\n=== Comparison with R ===" << std::endl;
        
        // Build R model for prediction
        RBFModel r_model;
        r_model.weights = r_weights;
        r_model.centers = r_centers;
        r_model.sigma = r_sigma;
        r_model.valid = true;
        
        Eigen::VectorXd y_pred_r = rbf_predict(r_model, x);
        double mse_r = (y - y_pred_r).squaredNorm() / y.size();
        std::cout << "R MSE: " << mse_r << std::endl;
        std::cout << "C++ MSE: " << mse_cpp << std::endl;
        
        // Compute difference between predictions
        double pred_diff = (y_pred_cpp - y_pred_r).norm();
        std::cout << "\nPrediction difference (L2 norm): " << pred_diff << std::endl;
        
        // Compute MSE between R and C++ predictions
        double mse_diff = (y_pred_cpp - y_pred_r).squaredNorm() / y.size();
        std::cout << "MSE between R and C++ predictions: " << mse_diff << std::endl;
        
        // Compare parameters
        if (model.centers.size() == r_centers.size()) {
            double center_diff = (model.centers - r_centers).norm();
            double weight_diff = (model.weights - r_weights).norm();
            double sigma_diff = (model.sigma - r_sigma).norm();
            
            std::cout << "\nParameter differences (L2 norm):" << std::endl;
            std::cout << "  Centers: " << center_diff << std::endl;
            std::cout << "  Weights: " << weight_diff << std::endl;
            std::cout << "  Sigmas: " << sigma_diff << std::endl;
        }
        
        std::cout << "\n=== Evaluation Summary ===" << std::endl;
        if (mse_diff < 1e-6) {
            std::cout << "PASS: R and C++ produce nearly identical results" << std::endl;
        } else if (mse_diff < 1.0) {
            std::cout << "PASS: R and C++ results are close (MSE < 1.0)" << std::endl;
        } else {
            std::cout << "WARNING: R and C++ results differ significantly" << std::endl;
        }
    } else {
        std::cout << "\nNote: R results not found. Run evaluate_rbf.R first." << std::endl;
    }
    
    // Save C++ results
    std::ofstream out("cpp_results.csv");
    out << "weights,centers,sigma\n";
    for (int i = 0; i < model.weights.size(); ++i) {
        out << model.weights(i) << "," << model.centers(i) << "," << model.sigma(i) << "\n";
    }
    out.close();
    std::cout << "\nC++ results saved to cpp_results.csv" << std::endl;
    
    return 0;
}
