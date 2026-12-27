#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <Eigen/Dense>

#include "rbf_fit.h"
#include "mzxml_parser.h"
#include "data_loader.h"
#include "xlsx_writer.h"

namespace fs = std::filesystem;

// Extract filename without extension
static std::string get_filename_no_ext(const std::string& path) {
    fs::path p(path);
    return p.stem().string();
}

int main(int argc, char* argv[]) {
#ifdef MASSLINKER_REPLAY_FIXED_CACHE
    // Match the archived CPU encoder's GEMM blocking before the first fit.
    // These are software hints in bytes. No CPU or system settings change.
    Eigen::setCpuCacheSizes(49152, 3145728, 37748736);
#endif
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <work_dir> <output_dir> <polarity> [data_dir] [--method pinv|ridge|nnls|compare]" << std::endl;
        std::cerr << "  work_dir: Directory containing mzXML/mzML files" << std::endl;
        std::cerr << "  output_dir: Output directory" << std::endl;
        std::cerr << "  polarity: 'positive' or 'negative'" << std::endl;
        std::cerr << "  data_dir: Directory containing compounds.csv, pathways.csv, pathway_ids.txt (default: same as executable)" << std::endl;
        std::cerr << "  --method: Weight solving method (default: ridge)" << std::endl;
        std::cerr << "  --intensity-min <v>: Minimum peak intensity counted into window sums (default: 1000)" << std::endl;
        std::cerr << "    pinv   - Moore-Penrose pseudoinverse (fastest, may have negative weights)" << std::endl;
        std::cerr << "    ridge  - Ridge regression L2 (most stable, may have negative weights)" << std::endl;
        std::cerr << "    nnls   - Non-Negative Least Squares (guarantees w >= 0, slowest)" << std::endl;
        std::cerr << "    compare- Run all methods and report MSE comparison" << std::endl;
        return 1;
    }
    
    std::string work_dir = argv[1];
    std::string output_dir = argv[2];
    std::string polarity = argv[3];
    std::string data_dir = ".";
    std::string method_str = "ridge";
    int kernel_num_arg = 20;
    std::string mse_csv = "";
    double intensity_min = 1000.0;  // 峰强度计入窗口求和的最小阈值(默认与原实现一致)

    // Parse optional arguments
    for (int i = 4; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--method" && i + 1 < argc) {
            method_str = argv[++i];
        } else if (arg == "--kernel-num" && i + 1 < argc) {
            kernel_num_arg = std::stoi(argv[++i]);
        } else if (arg == "--mse-out" && i + 1 < argc) {
            mse_csv = argv[++i];
        } else if (arg == "--intensity-min" && i + 1 < argc) {
            intensity_min = std::stod(argv[++i]);
        } else if (arg[0] != '-') {
            data_dir = arg;
        }
    }
    
    // Determine weight method (all use correct gradient by default)
    WeightMethod method = WeightMethod::RIDGE;
    GradientType grad_type = GradientType::CORRECT;
    bool compare_mode = false;
    if (method_str == "pinv") {
        method = WeightMethod::PINV;
    } else if (method_str == "nnls") {
        method = WeightMethod::NNLS;
    } else if (method_str == "ridge") {
        method = WeightMethod::RIDGE;
    } else if (method_str == "compare") {
        compare_mode = true;
    }
    
    std::cout << "Weight method: " << method_str << ", kernel_num: " << kernel_num_arg << ", intensity_min: " << intensity_min << std::endl;
    
    // MSE output file
    std::ofstream mse_file;
    if (!mse_csv.empty()) {
        mse_file.open(mse_csv, std::ios::app);
        // Write header only if file is new/empty
        mse_file.seekp(0, std::ios::end);
        if (mse_file.tellp() == 0) {
            mse_file << "sample,kernel_num,mse" << std::endl;
        }
    }
    
    // Load compound data
    std::string compounds_file = data_dir + "/compounds.csv";
    std::string pathways_file = data_dir + "/pathways.csv";
    std::string pathway_ids_file = data_dir + "/pathway_ids.txt";
    
    std::cout << "Loading compounds from " << compounds_file << std::endl;
    std::vector<Compound> compounds = DataLoader::load_compounds(compounds_file);
    std::cout << "Loaded " << compounds.size() << " compounds" << std::endl;
    
    std::cout << "Loading pathways from " << pathways_file << std::endl;
    std::vector<Pathway> pathways = DataLoader::load_pathways(pathways_file);
    std::cout << "Loaded " << pathways.size() << " pathways" << std::endl;
    
    std::cout << "Loading pathway IDs from " << pathway_ids_file << std::endl;
    std::vector<std::string> pathway_ids = DataLoader::load_pathway_ids(pathway_ids_file);
    std::cout << "Loaded " << pathway_ids.size() << " pathway IDs" << std::endl;
    
    // Adjust mz for polarity
    DataLoader::adjust_mz_for_polarity(compounds, polarity);
    
    // Build compound lookup map
    auto compound_map = DataLoader::build_compound_map(compounds);
    
    // Create output directory
    fs::create_directories(output_dir);
    
    // Process each mzXML file in work_dir
    for (const auto& entry : fs::directory_iterator(work_dir)) {
        if (!entry.is_regular_file()) continue;
        
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext != ".mzxml" && ext != ".mzml") continue;
        
        std::string file_path = entry.path().string();
        std::string file_name = get_filename_no_ext(file_path);
        
        std::cout << "\nProcessing: " << file_path << std::endl;
        
        // Parse mzXML file
        std::vector<Scan> scans = MzXMLParser::parse(file_path);
        std::cout << "Parsed " << scans.size() << " scans" << std::endl;
        
        if (scans.empty()) {
            std::cerr << "Warning: No scans found in " << file_path << std::endl;
            continue;
        }
        
        // Extract retention times and normalize
        Eigen::VectorXd rt(scans.size());
        for (size_t i = 0; i < scans.size(); ++i) {
            rt(i) = scans[i].retention_time;
        }
        
        // Normalize rt: (rt - rt[0]) / rt[last] * 1800 (matching R exactly)
        double rt_first = rt(0);
        double rt_last = rt(rt.size() - 1);
        if (rt_last > 0) {
            rt = (rt.array() - rt_first) / rt_last * 1800.0;
        }
        
        // Process each pathway
        XlsxWriter workbook;
        
        for (size_t p = 0; p < pathways.size(); ++p) {
            const Pathway& pathway = pathways[p];
            std::string pathway_id = (p < pathway_ids.size()) ? pathway_ids[p] : pathway.id;
            
            // Find compounds in this pathway that exist in our compound list
            std::vector<std::string> pathway_compounds;
            for (const auto& cid : pathway.compound_ids) {
                if (compound_map.find(cid) != compound_map.end()) {
                    pathway_compounds.push_back(cid);
                }
            }
            
            if (pathway_compounds.empty()) {
                // Add empty sheet
                workbook.addWorksheet(pathway_id, Eigen::MatrixXd(0, 0));
                continue;
            }
            
            int num_compounds = pathway_compounds.size();
            int num_scans = scans.size();
            
            // Build mz_zip_frame: for each scan, for each compound, sum intensities > 1000 in mz range
            Eigen::MatrixXd mz_zip_frame(num_scans, num_compounds);
            mz_zip_frame.setZero();
            
            for (int k = 0; k < num_scans; ++k) {
                const auto& peaks = scans[k].peaks;
                for (int j = 0; j < num_compounds; ++j) {
                    const Compound& comp = compound_map[pathway_compounds[j]];
                    double sum = 0.0;
                    for (const auto& peak : peaks) {
                        if (peak.first > comp.mz_min && peak.first < comp.mz_max) {
                            if (peak.second > intensity_min) {
                                sum += peak.second;
                            }
                        }
                    }
                    mz_zip_frame(k, j) = sum;
                }
            }
            
            // Fit RBF model for each compound
            int kernel_num = kernel_num_arg;
            Eigen::MatrixXd result(kernel_num, num_compounds * 3);
            result.setZero();
            
            // Column names
            std::vector<std::string> col_names;
            col_names.reserve(num_compounds * 3);
            for (int j = 0; j < num_compounds; ++j) {
                col_names.push_back(pathway_id + "_" + pathway_compounds[j] + "_weights");
                col_names.push_back(pathway_id + "_" + pathway_compounds[j] + "_centers");
                col_names.push_back(pathway_id + "_" + pathway_compounds[j] + "_sigmas");
            }
            
            // MSE accumulators for compare mode (6 combinations)
            double mse[6] = {0};
            int mse_count = 0;
            
            for (int j = 0; j < num_compounds; ++j) {
                Eigen::VectorXd y = mz_zip_frame.col(j);
                
                if (compare_mode) {
                    // 6 combinations: {orig_grad, correct_grad} x {pinv, nnls, ridge}
                    RBFModel m0 = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, WeightMethod::PINV, GradientType::ORIGINAL);
                    RBFModel m1 = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, WeightMethod::NNLS, GradientType::ORIGINAL);
                    RBFModel m2 = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, WeightMethod::RIDGE, GradientType::ORIGINAL);
                    RBFModel m3 = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, WeightMethod::PINV, GradientType::CORRECT);
                    RBFModel m4 = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, WeightMethod::NNLS, GradientType::CORRECT);
                    RBFModel m5 = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, WeightMethod::RIDGE, GradientType::CORRECT);
                    
                    mse[0] += m0.mse; mse[1] += m1.mse; mse[2] += m2.mse;
                    mse[3] += m3.mse; mse[4] += m4.mse; mse[5] += m5.mse;
                    mse_count++;
                    
                    // Use PINV+ORIGINAL for output (baseline)
                    int base_col = j * 3;
                    for (int i = 0; i < kernel_num && i < m0.weights.size(); ++i) {
                        result(i, base_col) = m0.weights(i);
                        result(i, base_col + 1) = m0.centers(i);
                        result(i, base_col + 2) = m0.sigma(i);
                    }
                } else {
                    RBFModel model = rbf_fit(rt, y, kernel_num, 30.0, 5.0, 60.0, 10, method, grad_type);
                    
                    // Output MSE if requested
                    if (mse_file.is_open()) {
                        mse_file << file_name << "," << kernel_num << "," << model.mse << std::endl;
                    }
                    
                    int base_col = j * 3;
                    for (int i = 0; i < kernel_num && i < model.weights.size(); ++i) {
                        result(i, base_col) = model.weights(i);
                        result(i, base_col + 1) = model.centers(i);
                        result(i, base_col + 2) = model.sigma(i);
                    }
                }
            }
            
            if (compare_mode && mse_count > 0) {
                std::cout << "    MSE avg - orig|pinv: " << mse[0] / mse_count
                          << " | orig|nnls: " << mse[1] / mse_count
                          << " | orig|ridge: " << mse[2] / mse_count
                          << " | corr|pinv: " << mse[3] / mse_count
                          << " | corr|nnls: " << mse[4] / mse_count
                          << " | corr|ridge: " << mse[5] / mse_count << std::endl;
            }
            
            workbook.addWorksheet(pathway_id, result, col_names);
            
            std::cout << "  Pathway " << pathway_id << ": " << num_compounds << " compounds, result size: " << result.rows() << "x" << result.cols() << std::endl;
            
            if ((p + 1) % 50 == 0) {
                std::cout << "Processed " << (p + 1) << "/" << pathways.size() << " pathways" << std::endl;
            }
        }
        
        // Create output subdirectory
        std::string file_output_dir = output_dir + "/" + file_name;
        fs::create_directories(file_output_dir);
        
        // Save workbook
        std::string output_file = file_output_dir + "/" + file_name + ".xlsx";
        std::cout << "Saving to " << output_file << std::endl;
        if (workbook.save(output_file)) {
            std::cout << "Successfully saved " << output_file << std::endl;
        } else {
            std::cerr << "Error: Failed to save " << output_file << std::endl;
        }
    }
    
    std::cout << "\nDone!" << std::endl;
    return 0;
}
