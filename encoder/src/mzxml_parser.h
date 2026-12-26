#ifndef MZXML_PARSER_H
#define MZXML_PARSER_H

#include <vector>
#include <string>
#include <utility>

struct Scan {
    double retention_time;  // in seconds
    std::vector<std::pair<double, double>> peaks;  // (mz, intensity) pairs
};

class MzXMLParser {
public:
    // Parse mzXML or mzML file and return scans
    static std::vector<Scan> parse(const std::string& filename);
    
private:
    // Detect file format
    enum class FileFormat { UNKNOWN, MZXML, MZML };
    static FileFormat detect_format(const std::string& content);
    
    // Parse mzXML format
    static std::vector<Scan> parse_mzxml(const std::string& content);
    
    // Parse mzML format
    static std::vector<Scan> parse_mzml(const std::string& content);
    
    // Base64 decoding
    static std::vector<unsigned char> base64_decode(const std::string& encoded);
    
    // Zlib decompression
    static std::vector<unsigned char> zlib_decompress(const std::vector<unsigned char>& compressed);
    
    // Parse retention time string (PTxxxS format for mzXML)
    static double parse_retention_time_mzxml(const std::string& rt_str);
    
    // Simple XML tag content extractor
    static std::string get_tag_content(const std::string& xml, const std::string& tag, size_t start_pos = 0);
    static std::string get_attr_value(const std::string& tag_content, const std::string& attr_name);
};

#endif // MZXML_PARSER_H
