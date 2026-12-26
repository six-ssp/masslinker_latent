#include "mzxml_parser.h"
#include "file_util.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <cstring>
#include <algorithm>
#include <zlib.h>

// Base64 decoding table
static const std::string base64_chars = 
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789+/";

static inline bool is_base64(unsigned char c) {
    return (isalnum(c) || (c == '+') || (c == '/'));
}

std::vector<unsigned char> MzXMLParser::base64_decode(const std::string& encoded_string) {
    size_t in_len = encoded_string.size();
    int i = 0, j = 0, in_ = 0;
    unsigned char char_array_4[4], char_array_3[3];
    std::vector<unsigned char> ret;
    ret.reserve(in_len * 3 / 4);
    
    while (in_len-- && (encoded_string[in_] != '=') && is_base64(encoded_string[in_])) {
        char_array_4[i++] = encoded_string[in_]; in_++;
        if (i == 4) {
            for (i = 0; i < 4; i++)
                char_array_4[i] = base64_chars.find(char_array_4[i]);
            
            char_array_3[0] = (char_array_4[0] << 2) + ((char_array_4[1] & 0x30) >> 4);
            char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
            char_array_3[2] = ((char_array_4[2] & 0x3) << 6) + char_array_4[3];
            
            for (i = 0; i < 3; i++)
                ret.push_back(char_array_3[i]);
            i = 0;
        }
    }
    
    if (i) {
        for (j = i; j < 4; j++)
            char_array_4[j] = 0;
        
        for (j = 0; j < 4; j++)
            char_array_4[j] = base64_chars.find(char_array_4[j]);
        
        char_array_3[0] = (char_array_4[0] << 2) + ((char_array_4[1] & 0x30) >> 4);
        char_array_3[1] = ((char_array_4[1] & 0xf) << 4) + ((char_array_4[2] & 0x3c) >> 2);
        char_array_3[2] = ((char_array_4[2] & 0x3) << 6) + char_array_4[3];
        
        for (j = 0; j < i - 1; j++)
            ret.push_back(char_array_3[j]);
    }
    
    return ret;
}

std::vector<unsigned char> MzXMLParser::zlib_decompress(const std::vector<unsigned char>& compressed) {
    std::vector<unsigned char> result;
    
    if (compressed.empty()) return result;
    
    // Estimate decompressed size (start with 4x compressed size)
    uLongf dest_len = compressed.size() * 4;
    result.resize(dest_len);
    
    int ret = uncompress(result.data(), &dest_len, compressed.data(), compressed.size());
    
    // If buffer was too small, retry with larger buffer
    while (ret == Z_BUF_ERROR) {
        dest_len *= 2;
        result.resize(dest_len);
        ret = uncompress(result.data(), &dest_len, compressed.data(), compressed.size());
    }
    
    if (ret == Z_OK) {
        result.resize(dest_len);
    } else {
        std::cerr << "Zlib decompression failed with error: " << ret << std::endl;
        result.clear();
    }
    
    return result;
}

MzXMLParser::FileFormat MzXMLParser::detect_format(const std::string& content) {
    if (content.find("<mzML") != std::string::npos || 
        content.find("<indexedmzML") != std::string::npos) {
        return FileFormat::MZML;
    }
    if (content.find("<mzXML") != std::string::npos) {
        return FileFormat::MZXML;
    }
    return FileFormat::UNKNOWN;
}

double MzXMLParser::parse_retention_time_mzxml(const std::string& rt_str) {
    // Format: PTxxxS or PTxxx.xxxxS
    std::string s = rt_str;
    if (s.substr(0, 2) == "PT") {
        s = s.substr(2);
    }
    if (s.back() == 'S' || s.back() == 's') {
        s = s.substr(0, s.size() - 1);
    }
    return std::stod(s);
}

std::string MzXMLParser::get_attr_value(const std::string& tag_content, const std::string& attr_name) {
    std::string search = attr_name + "=\"";
    size_t pos = tag_content.find(search);
    if (pos == std::string::npos) {
        search = attr_name + "='";
        pos = tag_content.find(search);
        if (pos == std::string::npos) return "";
    }
    pos += search.length();
    char quote = tag_content[pos - 1];
    size_t end = tag_content.find(quote, pos);
    if (end == std::string::npos) return "";
    return tag_content.substr(pos, end - pos);
}

std::vector<Scan> MzXMLParser::parse(const std::string& filename) {
    // Read entire file (wide-path open: supports Chinese directory names).
    std::ifstream file;
    if (!fileutil::open_read(file, filename, std::ios::binary)) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return {};
    }
    
    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string content = buffer.str();
    file.close();
    
    FileFormat format = detect_format(content);
    
    switch (format) {
        case FileFormat::MZML:
            std::cout << "Detected mzML format" << std::endl;
            return parse_mzml(content);
        case FileFormat::MZXML:
            std::cout << "Detected mzXML format" << std::endl;
            return parse_mzxml(content);
        default:
            std::cerr << "Error: Unknown file format" << std::endl;
            return {};
    }
}

std::vector<Scan> MzXMLParser::parse_mzxml(const std::string& content) {
    std::vector<Scan> scans;
    
    size_t pos = 0;
    while ((pos = content.find("<scan", pos)) != std::string::npos) {
        size_t tag_end = content.find(">", pos);
        if (tag_end == std::string::npos) break;
        
        std::string scan_tag = content.substr(pos, tag_end - pos + 1);
        bool self_closing = (scan_tag.back() == '/' && scan_tag[scan_tag.size()-2] == '/');
        
        Scan scan;
        
        std::string rt_str = get_attr_value(scan_tag, "retentionTime");
        if (!rt_str.empty()) {
            scan.retention_time = parse_retention_time_mzxml(rt_str);
        }
        
        size_t scan_content_start = tag_end + 1;
        size_t scan_end;
        
        if (self_closing) {
            scan_end = tag_end + 1;
        } else {
            int depth = 1;
            size_t search_pos = scan_content_start;
            while (depth > 0 && search_pos < content.size()) {
                size_t next_open = content.find("<scan", search_pos);
                size_t next_close = content.find("</scan>", search_pos);
                
                if (next_close == std::string::npos) break;
                
                if (next_open != std::string::npos && next_open < next_close) {
                    depth++;
                    search_pos = next_open + 5;
                } else {
                    depth--;
                    if (depth == 0) {
                        scan_end = next_close;
                    }
                    search_pos = next_close + 7;
                }
            }
            if (depth != 0) scan_end = content.size();
        }
        
        std::string scan_content = content.substr(scan_content_start, scan_end - scan_content_start);
        
        size_t peaks_start = scan_content.find("<peaks");
        if (peaks_start != std::string::npos) {
            size_t peaks_tag_end = scan_content.find(">", peaks_start);
            std::string peaks_tag = scan_content.substr(peaks_start, peaks_tag_end - peaks_start + 1);
            
            std::string precision_str = get_attr_value(peaks_tag, "precision");
            int precision = 32;
            if (!precision_str.empty()) {
                precision = std::stoi(precision_str);
            }
            
            std::string byte_order = get_attr_value(peaks_tag, "byteOrder");
            bool network_order = (byte_order == "network");
            
            size_t data_start = peaks_tag_end + 1;
            size_t data_end = scan_content.find("</peaks>", data_start);
            if (data_end == std::string::npos) {
                data_end = scan_content.find("/>", data_start);
            }
            
            if (data_end != std::string::npos) {
                std::string base64_data = scan_content.substr(data_start, data_end - data_start);
                base64_data.erase(std::remove_if(base64_data.begin(), base64_data.end(), ::isspace), base64_data.end());
                
                if (!base64_data.empty()) {
                    std::vector<unsigned char> binary_data = base64_decode(base64_data);
                    
                    size_t num_values = binary_data.size() / (precision / 8);
                    size_t num_peaks = num_values / 2;
                    
                    scan.peaks.reserve(num_peaks);
                    
                    for (size_t i = 0; i < num_peaks; ++i) {
                        float mz, intensity;
                        
                        if (precision == 32) {
                            size_t offset = i * 8;
                            if (offset + 8 <= binary_data.size()) {
                                if (network_order) {
                                    unsigned char* mz_ptr = reinterpret_cast<unsigned char*>(&mz);
                                    unsigned char* int_ptr = reinterpret_cast<unsigned char*>(&intensity);
                                    for (int b = 0; b < 4; ++b) {
                                        mz_ptr[3-b] = binary_data[offset + b];
                                        int_ptr[3-b] = binary_data[offset + 4 + b];
                                    }
                                } else {
                                    std::memcpy(&mz, &binary_data[offset], 4);
                                    std::memcpy(&intensity, &binary_data[offset + 4], 4);
                                }
                                scan.peaks.emplace_back(static_cast<double>(mz), static_cast<double>(intensity));
                            }
                        } else if (precision == 64) {
                            size_t offset = i * 16;
                            if (offset + 16 <= binary_data.size()) {
                                double mz_d, intensity_d;
                                if (network_order) {
                                    unsigned char* mz_ptr = reinterpret_cast<unsigned char*>(&mz_d);
                                    unsigned char* int_ptr = reinterpret_cast<unsigned char*>(&intensity_d);
                                    for (int b = 0; b < 8; ++b) {
                                        mz_ptr[7-b] = binary_data[offset + b];
                                        int_ptr[7-b] = binary_data[offset + 8 + b];
                                    }
                                } else {
                                    std::memcpy(&mz_d, &binary_data[offset], 8);
                                    std::memcpy(&intensity_d, &binary_data[offset + 8], 8);
                                }
                                scan.peaks.emplace_back(mz_d, intensity_d);
                            }
                        }
                    }
                }
            }
        }
        
        scans.push_back(scan);
        pos = scan_end + 1;
    }
    
    return scans;
}

std::vector<Scan> MzXMLParser::parse_mzml(const std::string& content) {
    std::vector<Scan> scans;
    
    size_t pos = 0;
    while ((pos = content.find("<spectrum", pos)) != std::string::npos) {
        // Find the end of this spectrum element
        size_t spectrum_end = content.find("</spectrum>", pos);
        if (spectrum_end == std::string::npos) break;
        
        std::string spectrum_content = content.substr(pos, spectrum_end - pos + 11);
        
        Scan scan;
        
        // Find retention time (scan start time)
        // Look for: <cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="0.0217166673" unitCvRef="UO" unitAccession="UO:0000031" unitName="minute"/>
        size_t rt_pos = spectrum_content.find("MS:1000016");
        if (rt_pos != std::string::npos) {
            // Find the cvParam tag containing this
            size_t cvparam_start = spectrum_content.rfind("<cvParam", rt_pos);
            size_t cvparam_end = spectrum_content.find("/>", rt_pos);
            if (cvparam_start != std::string::npos && cvparam_end != std::string::npos) {
                std::string cvparam = spectrum_content.substr(cvparam_start, cvparam_end - cvparam_start + 2);
                std::string value_str = get_attr_value(cvparam, "value");
                std::string unit_str = get_attr_value(cvparam, "unitName");
                
                if (!value_str.empty()) {
                    double rt_value = std::stod(value_str);
                    // Convert to seconds if in minutes
                    if (unit_str == "minute" || unit_str == "min") {
                        rt_value *= 60.0;
                    }
                    scan.retention_time = rt_value;
                }
            }
        }
        
        // Find binary data arrays
        std::vector<double> mz_array;
        std::vector<double> intensity_array;
        
        size_t bda_pos = 0;
        while ((bda_pos = spectrum_content.find("<binaryDataArray", bda_pos)) != std::string::npos) {
            size_t bda_end = spectrum_content.find("</binaryDataArray>", bda_pos);
            if (bda_end == std::string::npos) break;
            
            std::string bda_content = spectrum_content.substr(bda_pos, bda_end - bda_pos + 18);
            
            // Check if this is m/z or intensity array
            bool is_mz = (bda_content.find("MS:1000514") != std::string::npos);  // m/z array
            bool is_intensity = (bda_content.find("MS:1000515") != std::string::npos);  // intensity array
            bool is_64bit = (bda_content.find("MS:1000523") != std::string::npos);  // 64-bit float
            bool is_32bit = (bda_content.find("MS:1000521") != std::string::npos);  // 32-bit float
            bool is_zlib = (bda_content.find("MS:1000574") != std::string::npos);  // zlib compression
            
            if (!is_mz && !is_intensity) {
                bda_pos = bda_end + 1;
                continue;
            }
            
            // Find binary data
            size_t binary_start = bda_content.find("<binary>");
            size_t binary_end = bda_content.find("</binary>");
            
            if (binary_start != std::string::npos && binary_end != std::string::npos) {
                binary_start += 8;  // length of "<binary>"
                std::string base64_data = bda_content.substr(binary_start, binary_end - binary_start);
                base64_data.erase(std::remove_if(base64_data.begin(), base64_data.end(), ::isspace), base64_data.end());
                
                if (!base64_data.empty()) {
                    std::vector<unsigned char> binary_data = base64_decode(base64_data);
                    
                    // Decompress if needed
                    if (is_zlib) {
                        binary_data = zlib_decompress(binary_data);
                    }
                    
                    // Parse binary data
                    std::vector<double> values;
                    if (is_64bit) {
                        size_t num_values = binary_data.size() / 8;
                        values.resize(num_values);
                        for (size_t i = 0; i < num_values; ++i) {
                            double val;
                            std::memcpy(&val, &binary_data[i * 8], 8);
                            values[i] = val;
                        }
                    } else if (is_32bit) {
                        size_t num_values = binary_data.size() / 4;
                        values.resize(num_values);
                        for (size_t i = 0; i < num_values; ++i) {
                            float val;
                            std::memcpy(&val, &binary_data[i * 4], 4);
                            values[i] = static_cast<double>(val);
                        }
                    }
                    
                    if (is_mz) {
                        mz_array = values;
                    } else if (is_intensity) {
                        intensity_array = values;
                    }
                }
            }
            
            bda_pos = bda_end + 1;
        }
        
        // Combine m/z and intensity arrays
        size_t num_peaks = std::min(mz_array.size(), intensity_array.size());
        scan.peaks.reserve(num_peaks);
        for (size_t i = 0; i < num_peaks; ++i) {
            scan.peaks.emplace_back(mz_array[i], intensity_array[i]);
        }
        
        scans.push_back(scan);
        pos = spectrum_end + 11;
    }
    
    return scans;
}
