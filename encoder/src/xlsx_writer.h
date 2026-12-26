#ifndef XLSX_WRITER_H
#define XLSX_WRITER_H

#include <vector>
#include <string>
#include <Eigen/Dense>

// Simple xlsx writer that creates valid xlsx files
// Uses store (no compression) method for simplicity
class XlsxWriter {
public:
    XlsxWriter();
    
    // Add a worksheet with data
    // data: matrix where each row is a record, columns are: weights, centers, sigmas (repeated)
    // col_names: optional column headers (first row)
    void addWorksheet(const std::string& name, const Eigen::MatrixXd& data,
                      const std::vector<std::string>& col_names = {});
    
    // Save workbook to file
    bool save(const std::string& filename);
    
private:
    struct Sheet {
        std::string name;
        Eigen::MatrixXd data;
        std::vector<std::string> col_names;
    };
    
    std::vector<Sheet> sheets_;
    
    // Generate XML content for a sheet
    std::string generateSheetXml(const Eigen::MatrixXd& data, const std::vector<std::string>& col_names = {});
    
    // Generate workbook XML
    std::string generateWorkbookXml();
    
    // Generate content types XML
    std::string generateContentTypesXml();
    
    // Generate relationships XML
    std::string generateRelsXml();
    
    // Generate workbook relationships XML
    std::string generateWorkbookRelsXml();
    
    // Write ZIP file (store method, no compression)
    bool writeZip(const std::string& filename, const std::vector<std::pair<std::string, std::string>>& files);
    
    // CRC32 calculation
    static unsigned int crc32(const unsigned char* data, size_t length);
};

#endif // XLSX_WRITER_H
