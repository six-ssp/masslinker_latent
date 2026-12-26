#ifndef RBF_FIT_H
#define RBF_FIT_H

#include <vector>
#include <string>
#include <Eigen/Dense>

// Weight solving method
enum class WeightMethod {
    PINV,   // Moore-Penrose pseudoinverse (may produce negative weights)
    NNLS,   // Non-Negative Least Squares (Lawson-Hanson, guarantees w >= 0)
    RIDGE,  // Ridge regression (L2 regularized, may produce negative weights)
    V2      // Redesigned algorithm: peak init + correct gradient + NNLS-consistent optimization
};

// Gradient type for sigma optimization
enum class GradientType {
    ORIGINAL,  // R's original formula (weighted.mean(i) * y_pred)
    CORRECT    // True analytical gradient (w_i * G(k,i))
};

struct RBFModel {
    Eigen::VectorXd weights;
    Eigen::VectorXd centers;
    Eigen::VectorXd sigma;
    bool valid = false;
    double mse = 0.0;  // MSE of reconstruction vs original signal
};

// Main RBF fitting function
RBFModel rbf_fit(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                 int kernel_num = 20, double peak_center = 15.0,
                 double peak_width_min = 5.0, double peak_width_max = 60.0,
                 int max_iterations = 3000,
                 WeightMethod method = WeightMethod::PINV,
                 GradientType grad_type = GradientType::ORIGINAL,
                 unsigned int seed = 50);

// RBF kernel: exp(-(x-c)^2 / (2*sigma^2))
Eigen::VectorXd rbf_kernel(const Eigen::VectorXd& x, double c, double sigma);

// Predict using RBF model
Eigen::VectorXd rbf_predict(const RBFModel& model, const Eigen::VectorXd& x);

// Sample centers by intensity-weighted sampling
Eigen::VectorXd sample_by_intensity(int sample_count, const Eigen::VectorXd& intensity_list,
                                     const Eigen::VectorXd& candidates, unsigned int seed = 50);

// Optimize sigma using gradient descent
Eigen::VectorXd optimize_sigma(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                                const Eigen::VectorXd& centers, double peak_center,
                                double peak_width_min, double peak_width_max,
                                int max_iterations = 3000);

// Compute gradient for sigma optimization
Eigen::VectorXd compute_gradient(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                                  const Eigen::VectorXd& centers, const Eigen::VectorXd& weights,
                                  const Eigen::VectorXd& sigmas);

// Non-Negative Least Squares (Lawson-Hanson algorithm)
// Solves: min ||A*x - b||^2 subject to x >= 0
Eigen::VectorXd nnls_solve(const Eigen::MatrixXd& A, const Eigen::VectorXd& b);

// Ridge regression: w = (G^T G + lambda*I)^{-1} G^T y
Eigen::VectorXd ridge_solve(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, double lambda = 1e-4);

// Detect local maxima (peaks) in a signal
// Returns indices of peaks sorted by intensity (descending)
std::vector<int> detect_peaks(const Eigen::VectorXd& y, int smooth_window = 5);

// V2 RBF fitting: peak-based initialization + correct gradient + NNLS-consistent optimization
RBFModel rbf_fit_v2(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                    int kernel_num = 20, double peak_center = 30.0,
                    double peak_width_min = 5.0, double peak_width_max = 60.0,
                    int max_iterations = 50);

#endif // RBF_FIT_H
