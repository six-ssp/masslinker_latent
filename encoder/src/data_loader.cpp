#include "data_loader.h"
#include "file_util.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>

static std::vector<std::string> split(const std::string& s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) {
        tokens.push_back(token);
    }
    return tokens;
}

static std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n\"");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n\"");
    return s.substr(start, end - start + 1);
}

std::vector<Compound> DataLoader::load_compounds(const std::string& filename) {
    std::vector<Compound> compounds;
    std::ifstream file;
    if (!fileutil::open_read(file, filename)) {
        std::cerr << "Error: Cannot open compounds file " << filename << std::endl;
        return compounds;
    }
    
    std::string line;
    bool first_line = true;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty()) continue;
        
        // Skip header if present
        if (first_line) {
            first_line = false;
            if (line.find("id") != std::string::npos && line.find("mz") != std::string::npos) {
                continue;
            }
        }
        
        auto parts = split(line, ',');
        if (parts.size() >= 3) {
            Compound c;
            c.id = trim(parts[0]);
            try {
                c.mz_min = std::stod(trim(parts[1]));
                c.mz_max = std::stod(trim(parts[2]));
                compounds.push_back(c);
            } catch (...) {
                std::cerr << "Warning: Failed to parse compound line: " << line << std::endl;
            }
        }
    }
    
    return compounds;
}

std::vector<Pathway> DataLoader::load_pathways(const std::string& filename) {
    std::vector<Pathway> pathways;
    std::ifstream file;
    if (!fileutil::open_read(file, filename)) {
        std::cerr << "Error: Cannot open pathways file " << filename << std::endl;
        return pathways;
    }
    
    std::string line;
    bool first_line = true;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty()) continue;
        
        // Skip header if present
        if (first_line) {
            first_line = false;
            if (line.find("pathway") != std::string::npos || line.find("compound") != std::string::npos) {
                continue;
            }
        }
        
        auto parts = split(line, ',');
        if (parts.size() >= 2) {
            Pathway p;
            p.id = trim(parts[0]);
            // Compound IDs are semicolon-separated in the second column
            auto compound_ids = split(trim(parts[1]), ';');
            for (auto& cid : compound_ids) {
                cid = trim(cid);
                if (!cid.empty()) {
                    p.compound_ids.push_back(cid);
                }
            }
            pathways.push_back(p);
        }
    }
    
    return pathways;
}

std::vector<std::string> DataLoader::load_pathway_ids(const std::string& filename) {
    std::vector<std::string> ids;
    std::ifstream file;
    if (!fileutil::open_read(file, filename)) {
        std::cerr << "Error: Cannot open pathway IDs file " << filename << std::endl;
        return ids;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        line = trim(line);
        if (!line.empty()) {
            ids.push_back(line);
        }
    }
    
    return ids;
}

std::unordered_map<std::string, Compound> DataLoader::build_compound_map(const std::vector<Compound>& compounds) {
    std::unordered_map<std::string, Compound> map;
    for (const auto& c : compounds) {
        map[c.id] = c;
    }
    return map;
}

void DataLoader::adjust_mz_for_polarity(std::vector<Compound>& compounds, const std::string& polarity) {
    // Mass shift for a singly charged [M+H]+ or [M-H]- ion, in u.
    constexpr double proton_mass = 1.0072764665789;
    
    if (polarity == "positive") {
        for (auto& c : compounds) {
            c.mz_min += proton_mass;
            c.mz_max += proton_mass;
        }
    } else if (polarity == "negative") {
        for (auto& c : compounds) {
            c.mz_min -= proton_mass;
            c.mz_max -= proton_mass;
        }
    }
}
