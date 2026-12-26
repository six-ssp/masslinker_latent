#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>

struct Compound {
    std::string id;
    double mz_min;
    double mz_max;
};

struct Pathway {
    std::string id;
    std::vector<std::string> compound_ids;
};

class DataLoader {
public:
    // Load compounds from CSV file
    // Expected format: id,mz_min,mz_max
    static std::vector<Compound> load_compounds(const std::string& filename);
    
    // Load pathways from CSV file
    // Expected format: pathway_id,compound_id1;compound_id2;...
    static std::vector<Pathway> load_pathways(const std::string& filename);
    
    // Load pathway IDs from text file (one per line)
    static std::vector<std::string> load_pathway_ids(const std::string& filename);
    
    // Build compound lookup map
    static std::unordered_map<std::string, Compound> build_compound_map(const std::vector<Compound>& compounds);
    
    // Adjust mz values based on polarity
    static void adjust_mz_for_polarity(std::vector<Compound>& compounds, const std::string& polarity);
};

#endif // DATA_LOADER_H
