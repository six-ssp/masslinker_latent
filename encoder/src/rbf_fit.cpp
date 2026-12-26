#include "rbf_fit.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <numeric>
#include <Eigen/SVD>
#include <Eigen/QR>

// Moore-Penrose pseudoinverse using SVD (matches R's pracma::pinv)
static Eigen::MatrixXd pinv(const Eigen::MatrixXd& A) {
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd s = svd.singularValues();
    
    // Tolerance: max(dim(A)) * max(s) * eps (matching R's pracma::pinv)
    double tol = std::max(A.rows(), A.cols()) * s(0) * std::numeric_limits<double>::epsilon();
    
    // Invert singular values above tolerance
    Eigen::VectorXd s_inv(s.size());
    for (int i = 0; i < s.size(); ++i) {
        s_inv(i) = (s(i) > tol) ? (1.0 / s(i)) : 0.0;
    }
    
    // pinv(A) = V * diag(1/s) * U^T
    return svd.matrixV() * s_inv.asDiagonal() * svd.matrixU().transpose();
}

// RBF kernel: exp(-(x-c)^2 / (2*sigma^2))
Eigen::VectorXd rbf_kernel(const Eigen::VectorXd& x, double c, double sigma) {
    Eigen::VectorXd result(x.size());
    double sigma2 = sigma * sigma;
    for (int i = 0; i < x.size(); ++i) {
        double diff = x(i) - c;
        result(i) = std::exp(-(diff * diff) / (2.0 * sigma2));
    }
    return result;
}

// Sample centers by intensity-weighted sampling
// Replicates R's sample_by_intensity function with set.seed(50)
Eigen::VectorXd sample_by_intensity(int sample_count, const Eigen::VectorXd& intensity_list,
                                     const Eigen::VectorXd& candidates, unsigned int seed) {
    int n = intensity_list.size();
    if (n == 0) {
        return Eigen::VectorXd();
    }
    
    // Build prefix sum
    std::vector<double> prefix_sum(n + 1, 0.0);
    for (int i = 0; i < n; ++i) {
        prefix_sum[i + 1] = prefix_sum[i] + intensity_list(i);
    }
    
    double total_intensity = prefix_sum[n];
    if (total_intensity <= 0.0) {
        return Eigen::VectorXd();
    }
    
    // Generate random samples using Mersenne Twister (similar to R's default)
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(0.0, total_intensity);
    
    std::vector<double> ret;
    ret.reserve(sample_count);
    
    for (int s = 0; s < sample_count; ++s) {
        double sample = dist(gen);
        // Find the index using linear search (matching R's behavior)
        for (int j = 1; j <= n; ++j) {
            if (sample < prefix_sum[j]) {
                ret.push_back(candidates(j - 1));
                break;
            }
        }
    }
    
    // Sort the result (matching R's sort(ret))
    std::sort(ret.begin(), ret.end());
    
    // Convert to Eigen vector
    Eigen::VectorXd result(ret.size());
    for (size_t i = 0; i < ret.size(); ++i) {
        result(i) = ret[i];
    }
    return result;
}

// Compute gradient for sigma optimization
// Matches R's compute_gradient function
Eigen::VectorXd compute_gradient(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                                  const Eigen::VectorXd& centers, const Eigen::VectorXd& weights,
                                  const Eigen::VectorXd& sigmas) {
    int N = x.size();
    int P = centers.size();
    
    // Build G matrix
    Eigen::MatrixXd G_all(N, P);
    for (int j = 0; j < P; ++j) {
        G_all.col(j) = rbf_kernel(x, centers(j), sigmas(j));
    }
    
    // Compute weights using pseudoinverse (SVD-based, matching R's pracma::pinv)
    Eigen::VectorXd w = pinv(G_all) * y;
    
    // Compute predictions
    Eigen::VectorXd y_pred = G_all * w;
    
    // Compute gradient
    Eigen::VectorXd partial_derivative(P);
    for (int i = 0; i < P; ++i) {
        double sum = 0.0;
        double sigma3 = sigmas(i) * sigmas(i) * sigmas(i);
        double wi = static_cast<double>(i + 1);  // R's weighted.mean(i) where i is 1-indexed = i
        for (int k = 0; k < N; ++k) {
            double diff = x(k) - centers(i);
            // R code: mean(2*(y_pred-y)*weighted.mean(i)*y_pred*(x-centers[i])^2/sigmas[i]^3)
            // weighted.mean(i) = i (1-indexed) in R
            sum += 2.0 * (y_pred(k) - y(k)) * wi * y_pred(k) * (diff * diff) / sigma3;
        }
        partial_derivative(i) = sum / N;  // mean
    }
    return partial_derivative;
}

// Optimize sigma using gradient descent
// Supports all combinations of weight method and gradient type
Eigen::VectorXd optimize_sigma(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                                const Eigen::VectorXd& centers, double peak_center,
                                double peak_width_min, double peak_width_max,
                                int max_iterations,
                                WeightMethod weight_method = WeightMethod::PINV,
                                GradientType grad_type = GradientType::ORIGINAL) {
    int P = centers.size();
    int N = x.size();
    Eigen::VectorXd sigmas = Eigen::VectorXd::Constant(P, peak_center);
    double learning_rate = 0.0001;
    
    for (int iter = 0; iter < max_iterations; ++iter) {
        // Build G matrix
        Eigen::MatrixXd G_all(N, P);
        for (int j = 0; j < P; ++j) {
            G_all.col(j) = rbf_kernel(x, centers(j), sigmas(j));
        }
        
        // Compute weights using selected method
        Eigen::VectorXd weights;
        if (weight_method == WeightMethod::NNLS) {
            weights = nnls_solve(G_all, y);
        } else if (weight_method == WeightMethod::RIDGE) {
            weights = ridge_solve(G_all, y);
        } else {
            weights = pinv(G_all) * y;
        }
        
        // Compute predictions
        Eigen::VectorXd y_pred = G_all * weights;
        
        // Compute gradient based on selected type
        Eigen::VectorXd grad_sigmas(P);
        for (int i = 0; i < P; ++i) {
            double sum = 0.0;
            double sigma3 = sigmas(i) * sigmas(i) * sigmas(i);
            
            if (grad_type == GradientType::CORRECT) {
                // Correct gradient: dL/dsigma_i = (2/N) * sum_k [(y_pred-y) * w_i * G(k,i) * (x-c_i)^2 / sigma_i^3]
                double wi = weights(i);
                for (int k = 0; k < N; ++k) {
                    double diff = x(k) - centers(i);
                    sum += (y_pred(k) - y(k)) * wi * G_all(k, i) * (diff * diff) / sigma3;
                }
                grad_sigmas(i) = 2.0 * sum / N;
            } else {
                // R's original gradient
                double wi = static_cast<double>(i + 1);
                for (int k = 0; k < N; ++k) {
                    double diff = x(k) - centers(i);
                    sum += 2.0 * (y_pred(k) - y(k)) * wi * y_pred(k) * (diff * diff) / sigma3;
                }
                grad_sigmas(i) = sum / N;
            }
        }
        
        // Update sigmas
        sigmas = sigmas - learning_rate * grad_sigmas;
        
        // Clamp sigmas to [peak_width_min, peak_width_max]
        for (int i = 0; i < P; ++i) {
            if (sigmas(i) > peak_width_max) sigmas(i) = peak_width_max;
            if (sigmas(i) < peak_width_min) sigmas(i) = peak_width_min;
        }
    }
    
    return sigmas;
}

// Main RBF fitting function
RBFModel rbf_fit(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                 int kernel_num, double peak_center,
                 double peak_width_min, double peak_width_max,
                 int max_iterations, WeightMethod method, GradientType grad_type,
                 unsigned int seed) {
    RBFModel model;
    
    // Sample centers by intensity
    Eigen::VectorXd centers = sample_by_intensity(kernel_num, y.cwiseAbs(), x, seed);
    
    if (centers.size() == 0) {
        model.weights = Eigen::VectorXd::Zero(kernel_num);
        model.centers = Eigen::VectorXd::Zero(kernel_num);
        model.sigma = Eigen::VectorXd::Zero(kernel_num);
        model.valid = false;
        return model;
    }
    
    // Optimize sigmas with selected weight method and gradient type
    Eigen::VectorXd sigmas = optimize_sigma(x, y, centers, peak_center,
                                             peak_width_min, peak_width_max,
                                             max_iterations, method, grad_type);
    
    // Build G matrix
    int N = x.size();
    int P = centers.size();
    Eigen::MatrixXd G(N, P);
    for (int i = 0; i < P; ++i) {
        G.col(i) = rbf_kernel(x, centers(i), sigmas(i));
    }
    
    // Compute final weights using selected method
    Eigen::VectorXd weights;
    if (method == WeightMethod::NNLS) {
        weights = nnls_solve(G, y);
    } else if (method == WeightMethod::RIDGE) {
        weights = ridge_solve(G, y);
    } else {
        weights = pinv(G) * y;
    }
    
    // Compute MSE
    Eigen::VectorXd y_pred = G * weights;
    double mse = (y_pred - y).squaredNorm() / N;
    
    model.weights = weights;
    model.centers = centers;
    model.sigma = sigmas;
    model.mse = mse;
    model.valid = true;
    
    return model;
}

// Predict using RBF model
Eigen::VectorXd rbf_predict(const RBFModel& model, const Eigen::VectorXd& x) {
    int N = x.size();
    int P = model.centers.size();
    
    Eigen::MatrixXd G(N, P);
    for (int i = 0; i < P; ++i) {
        G.col(i) = rbf_kernel(x, model.centers(i), model.sigma(i));
    }
    
    return G * model.weights;
}

// Non-Negative Least Squares (Lawson-Hanson algorithm)
// Solves: min ||A*x - b||^2 subject to x >= 0
Eigen::VectorXd nnls_solve(const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
    int m = A.rows();
    int n = A.cols();
    
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    std::vector<bool> passive(n, false);  // passive set (free variables)
    
    double tol = 1e-10;
    int max_iter = 3 * n;  // max iterations to prevent infinite loop
    
    for (int iter = 0; iter < max_iter; ++iter) {
        // Compute gradient: w = A^T * (b - A*x)
        Eigen::VectorXd residual = b - A * x;
        Eigen::VectorXd w = A.transpose() * residual;
        
        // Find max w among active (non-passive) variables
        int t = -1;
        double w_max = tol;
        for (int i = 0; i < n; ++i) {
            if (!passive[i] && w(i) > w_max) {
                w_max = w(i);
                t = i;
            }
        }
        
        // If no positive gradient in active set, we're done
        if (t < 0) break;
        
        // Move t to passive set
        passive[t] = true;
        
        // Inner loop: solve unconstrained LS on passive set
        for (int inner = 0; inner < max_iter; ++inner) {
            // Count passive variables
            std::vector<int> p_idx;
            for (int i = 0; i < n; ++i) {
                if (passive[i]) p_idx.push_back(i);
            }
            
            int p_size = p_idx.size();
            if (p_size == 0) break;
            
            // Extract passive columns
            Eigen::MatrixXd A_p(m, p_size);
            for (int i = 0; i < p_size; ++i) {
                A_p.col(i) = A.col(p_idx[i]);
            }
            
            // Solve least squares: A_p * z_p = b
            Eigen::VectorXd z_p = A_p.colPivHouseholderQr().solve(b);
            
            // Check if all z_p > 0
            bool all_positive = true;
            for (int i = 0; i < p_size; ++i) {
                if (z_p(i) <= 0) {
                    all_positive = false;
                    break;
                }
            }
            
            if (all_positive) {
                // Accept solution
                x.setZero();
                for (int i = 0; i < p_size; ++i) {
                    x(p_idx[i]) = z_p(i);
                }
                break;
            }
            
            // Find alpha: step size to maintain non-negativity
            double alpha = std::numeric_limits<double>::max();
            for (int i = 0; i < p_size; ++i) {
                if (z_p(i) <= 0) {
                    int idx = p_idx[i];
                    double a = x(idx) / (x(idx) - z_p(i));
                    if (a < alpha) alpha = a;
                }
            }
            
            // Update x
            for (int i = 0; i < p_size; ++i) {
                int idx = p_idx[i];
                x(idx) = x(idx) + alpha * (z_p(i) - x(idx));
                // Move variables that hit zero back to active set
                if (std::abs(x(idx)) < tol) {
                    passive[idx] = false;
                }
            }
        }
    }
    
    // Ensure non-negativity (numerical cleanup)
    for (int i = 0; i < n; ++i) {
        if (x(i) < 0) x(i) = 0;
    }
    
    return x;
}

// Ridge regression: w = (G^T G + lambda*I)^{-1} G^T y
Eigen::VectorXd ridge_solve(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, double lambda) {
    int n = A.cols();
    Eigen::MatrixXd AtA = A.transpose() * A;
    AtA += lambda * Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd Atb = A.transpose() * b;
    return AtA.ldlt().solve(Atb);
}

// ============================================================================
// V2 Algorithm: Peak detection + correct gradient + NNLS-consistent optimization
// ============================================================================

// Detect local maxima (peaks) in a signal
// Returns indices of peaks sorted by intensity (descending)
std::vector<int> detect_peaks(const Eigen::VectorXd& y, int smooth_window) {
    int N = y.size();
    if (N < 3) return {};
    
    // Smooth with moving average
    Eigen::VectorXd smoothed(N);
    int half_w = smooth_window / 2;
    for (int i = 0; i < N; ++i) {
        double sum = 0.0;
        int count = 0;
        for (int j = std::max(0, i - half_w); j <= std::min(N - 1, i + half_w); ++j) {
            sum += y(j);
            count++;
        }
        smoothed(i) = sum / count;
    }
    
    // Find local maxima
    std::vector<std::pair<double, int>> peaks;  // (intensity, index)
    for (int i = 1; i < N - 1; ++i) {
        if (smoothed(i) > smoothed(i - 1) && smoothed(i) >= smoothed(i + 1)) {
            // Only consider peaks with positive intensity
            if (smoothed(i) > 0) {
                peaks.push_back({smoothed(i), i});
            }
        }
    }
    
    // Sort by intensity descending
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    
    // Extract indices
    std::vector<int> result;
    result.reserve(peaks.size());
    for (const auto& p : peaks) {
        result.push_back(p.second);
    }
    return result;
}

// Correct gradient for sigma optimization
// dL/dsigma_i = (2/N) * sum_k [ (y_pred(k) - y(k)) * w_i * G(k,i) * (x(k) - c_i)^2 / sigma_i^3 ]
static Eigen::VectorXd compute_gradient_v2(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                                            const Eigen::MatrixXd& G, const Eigen::VectorXd& weights,
                                            const Eigen::VectorXd& centers, const Eigen::VectorXd& sigmas) {
    int N = x.size();
    int P = centers.size();
    
    // Compute predictions
    Eigen::VectorXd y_pred = G * weights;
    Eigen::VectorXd residual = y_pred - y;  // (y_pred - y)
    
    Eigen::VectorXd grad(P);
    for (int i = 0; i < P; ++i) {
        double sigma3 = sigmas(i) * sigmas(i) * sigmas(i);
        double wi = weights(i);
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            double diff = x(k) - centers(i);
            // Correct gradient: residual * w_i * G(k,i) * (x-c)^2 / sigma^3
            sum += residual(k) * wi * G(k, i) * (diff * diff) / sigma3;
        }
        grad(i) = 2.0 * sum / N;
    }
    return grad;
}

// V2 sigma optimization: NNLS-consistent with adaptive learning rate
static Eigen::VectorXd optimize_sigma_v2(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                                          const Eigen::VectorXd& centers,
                                          double peak_width_min, double peak_width_max,
                                          int max_iterations) {
    int P = centers.size();
    int N = x.size();
    
    // Initialize sigmas: estimate from spacing between centers
    Eigen::VectorXd sigmas(P);
    for (int i = 0; i < P; ++i) {
        // Estimate initial sigma from distance to nearest neighbor
        double min_dist = peak_width_max;
        for (int j = 0; j < P; ++j) {
            if (i != j) {
                double d = std::abs(centers(i) - centers(j));
                if (d < min_dist) min_dist = d;
            }
        }
        // Initial sigma: half the distance to nearest neighbor, clamped
        sigmas(i) = std::max(peak_width_min, std::min(peak_width_max, min_dist * 0.5));
    }
    
    double lr = 0.1;  // Initial learning rate (much larger than V1's 0.0001)
    double lr_decay = 0.92;
    
    for (int iter = 0; iter < max_iterations; ++iter) {
        // Build G matrix
        Eigen::MatrixXd G(N, P);
        for (int j = 0; j < P; ++j) {
            G.col(j) = rbf_kernel(x, centers(j), sigmas(j));
        }
        
        // Solve NNLS for weights (consistent with final output)
        Eigen::VectorXd weights = nnls_solve(G, y);
        
        // Compute correct gradient
        Eigen::VectorXd grad = compute_gradient_v2(x, y, G, weights, centers, sigmas);
        
        // Gradient clipping to prevent instability
        double grad_norm = grad.norm();
        if (grad_norm > 1e6) {
            grad *= (1e6 / grad_norm);
        }
        
        // Update sigmas with adaptive learning rate
        sigmas = sigmas - lr * grad;
        
        // Clamp sigmas to valid range
        for (int i = 0; i < P; ++i) {
            if (sigmas(i) > peak_width_max) sigmas(i) = peak_width_max;
            if (sigmas(i) < peak_width_min) sigmas(i) = peak_width_min;
        }
        
        // Decay learning rate
        lr *= lr_decay;
    }
    
    return sigmas;
}

// V2 RBF fitting: peak-based initialization + correct gradient + NNLS-consistent optimization
RBFModel rbf_fit_v2(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                    int kernel_num, double peak_center,
                    double peak_width_min, double peak_width_max,
                    int max_iterations) {
    RBFModel model;
    int N = x.size();
    
    // Phase 1: Peak detection + hybrid center initialization
    std::vector<int> peak_indices = detect_peaks(y, 5);
    
    Eigen::VectorXd centers(kernel_num);
    int num_peak_centers = std::min(kernel_num / 2, (int)peak_indices.size());
    
    // Place first half of centers at detected peaks
    for (int i = 0; i < num_peak_centers; ++i) {
        centers(i) = x(peak_indices[i]);
    }
    
    // Fill remaining centers via intensity-weighted sampling
    int remaining = kernel_num - num_peak_centers;
    if (remaining > 0) {
        // Compute residual after peak centers (to avoid redundant sampling)
        Eigen::VectorXd residual = y.cwiseAbs();
        if (num_peak_centers > 0) {
            // Reduce intensity near already-placed centers
            for (int i = 0; i < num_peak_centers; ++i) {
                int pidx = peak_indices[i];
                int spread = 10;  // suppress nearby points
                for (int k = std::max(0, pidx - spread); k <= std::min(N - 1, pidx + spread); ++k) {
                    residual(k) *= 0.1;
                }
            }
        }
        
        Eigen::VectorXd sampled = sample_by_intensity(remaining, residual, x, 42);
        for (int i = 0; i < remaining && i < sampled.size(); ++i) {
            centers(num_peak_centers + i) = sampled(i);
        }
        // If sampling returned fewer, fill with uniform spacing
        for (int i = num_peak_centers + sampled.size(); i < kernel_num; ++i) {
            centers(i) = x(rand() % N);
        }
    }
    
    // Sort centers
    std::sort(centers.data(), centers.data() + kernel_num);
    
    // Phase 2: NNLS-consistent sigma optimization with correct gradient
    Eigen::VectorXd sigmas = optimize_sigma_v2(x, y, centers,
                                               peak_width_min, peak_width_max,
                                               max_iterations);
    
    // Phase 3: Final NNLS solve
    int P = centers.size();
    Eigen::MatrixXd G(N, P);
    for (int i = 0; i < P; ++i) {
        G.col(i) = rbf_kernel(x, centers(i), sigmas(i));
    }
    
    Eigen::VectorXd weights = nnls_solve(G, y);
    
    // Compute MSE
    Eigen::VectorXd y_pred = G * weights;
    double mse = (y_pred - y).squaredNorm() / N;
    
    model.weights = weights;
    model.centers = centers;
    model.sigma = sigmas;
    model.mse = mse;
    model.valid = true;
    
    return model;
}
