#include "xlsx_writer.h"
#include "file_util.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstring>

XlsxWriter::XlsxWriter() {}

void XlsxWriter::addWorksheet(const std::string& name, const Eigen::MatrixXd& data,
                              const std::vector<std::string>& col_names) {
    sheets_.push_back({name, data, col_names});
}

std::string XlsxWriter::generateSheetXml(const Eigen::MatrixXd& data, const std::vector<std::string>& col_names) {
    std::ostringstream ss;
    ss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
    ss << "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\n";
    ss << "<sheetData>\n";
    
    int row_offset = 0;
    
    // Write header row if column names provided
    if (!col_names.empty()) {
        ss << "<row r=\"1\">";
        for (int col = 0; col < (int)col_names.size(); ++col) {
            std::string col_letter;
            int c = col;
            do {
                col_letter = char('A' + (c % 26)) + col_letter;
                c = c / 26 - 1;
            } while (c >= 0);
            
            ss << "<c r=\"" << col_letter << "1\" t=\"inlineStr\">";
            ss << "<is><t>" << col_names[col] << "</t></is>";
            ss << "</c>";
        }
        ss << "</row>\n";
        row_offset = 1;
    }
    
    for (int row = 0; row < data.rows(); ++row) {
        ss << "<row r=\"" << (row + 1 + row_offset) << "\">";
        for (int col = 0; col < data.cols(); ++col) {
            // Column letter (A, B, C, ...)
            std::string col_letter;
            int c = col;
            do {
                col_letter = char('A' + (c % 26)) + col_letter;
                c = c / 26 - 1;
            } while (c >= 0);
            
            ss << "<c r=\"" << col_letter << (row + 1 + row_offset) << "\">";
            ss << "<v>" << std::setprecision(15) << data(row, col) << "</v>";
            ss << "</c>";
        }
        ss << "</row>\n";
    }
    
    ss << "</sheetData>\n";
    ss << "</worksheet>";
    return ss.str();
}

std::string XlsxWriter::generateWorkbookXml() {
    std::ostringstream ss;
    ss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
    ss << "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" ";
    ss << "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\n";
    ss << "<sheets>\n";
    
    for (size_t i = 0; i < sheets_.size(); ++i) {
        ss << "<sheet name=\"" << sheets_[i].name << "\" sheetId=\"" << (i + 1) 
           << "\" r:id=\"rId" << (i + 1) << "\"/>\n";
    }
    
    ss << "</sheets>\n";
    ss << "</workbook>";
    return ss.str();
}

std::string XlsxWriter::generateContentTypesXml() {
    std::ostringstream ss;
    ss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
    ss << "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n";
    ss << "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n";
    ss << "<Default Extension=\"xml\" ContentType=\"application/xml\"/>\n";
    ss << "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>\n";
    
    for (size_t i = 0; i < sheets_.size(); ++i) {
        ss << "<Override PartName=\"/xl/worksheets/sheet" << (i + 1) 
           << ".xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>\n";
    }
    
    ss << "</Types>";
    return ss.str();
}

std::string XlsxWriter::generateRelsXml() {
    std::ostringstream ss;
    ss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
    ss << "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n";
    ss << "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>\n";
    ss << "</Relationships>";
    return ss.str();
}

std::string XlsxWriter::generateWorkbookRelsXml() {
    std::ostringstream ss;
    ss << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
    ss << "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n";
    
    for (size_t i = 0; i < sheets_.size(); ++i) {
        ss << "<Relationship Id=\"rId" << (i + 1) 
           << "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" "
           << "Target=\"worksheets/sheet" << (i + 1) << ".xml\"/>\n";
    }
    
    ss << "</Relationships>";
    return ss.str();
}

// CRC32 lookup table
static unsigned int crc32_table[256];
static bool crc32_table_initialized = false;

static void init_crc32_table() {
    if (crc32_table_initialized) return;
    for (unsigned int i = 0; i < 256; ++i) {
        unsigned int c = i;
        for (int j = 0; j < 8; ++j) {
            if (c & 1)
                c = 0xEDB88320 ^ (c >> 1);
            else
                c = c >> 1;
        }
        crc32_table[i] = c;
    }
    crc32_table_initialized = true;
}

unsigned int XlsxWriter::crc32(const unsigned char* data, size_t length) {
    init_crc32_table();
    unsigned int crc = 0xFFFFFFFF;
    for (size_t i = 0; i < length; ++i) {
        crc = crc32_table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFF;
}

bool XlsxWriter::writeZip(const std::string& filename, const std::vector<std::pair<std::string, std::string>>& files) {
    std::ofstream out;
    if (!fileutil::open_write(out, filename, std::ios::binary)) return false;
    
    struct CentralDirEntry {
        std::string name;
        unsigned int crc;
        unsigned int size;
        unsigned int offset;
    };
    std::vector<CentralDirEntry> central_dir;
    
    unsigned int offset = 0;
    
    // Write local file headers and data
    for (const auto& file : files) {
        const std::string& name = file.first;
        const std::string& data = file.second;
        
        unsigned int crc = crc32(reinterpret_cast<const unsigned char*>(data.data()), data.size());
        unsigned int size = data.size();
        
        CentralDirEntry entry;
        entry.name = name;
        entry.crc = crc;
        entry.size = size;
        entry.offset = offset;
        central_dir.push_back(entry);
        
        // Local file header
        out.write("\x50\x4b\x03\x04", 4);  // Signature
        unsigned short version = 20;
        out.write(reinterpret_cast<char*>(&version), 2);
        unsigned short flags = 0;
        out.write(reinterpret_cast<char*>(&flags), 2);
        unsigned short method = 0;  // Store
        out.write(reinterpret_cast<char*>(&method), 2);
        unsigned short mod_time = 0;
        out.write(reinterpret_cast<char*>(&mod_time), 2);
        unsigned short mod_date = 0;
        out.write(reinterpret_cast<char*>(&mod_date), 2);
        out.write(reinterpret_cast<char*>(&crc), 4);
        unsigned int comp_size = size;
        out.write(reinterpret_cast<char*>(&comp_size), 4);
        unsigned int uncomp_size = size;
        out.write(reinterpret_cast<char*>(&uncomp_size), 4);
        unsigned short name_len = name.size();
        out.write(reinterpret_cast<char*>(&name_len), 2);
        unsigned short extra_len = 0;
        out.write(reinterpret_cast<char*>(&extra_len), 2);
        out.write(name.data(), name.size());
        out.write(data.data(), data.size());
        
        offset += 30 + name.size() + data.size();
    }
    
    unsigned int central_dir_offset = offset;
    unsigned int central_dir_size = 0;
    
    // Write central directory
    for (const auto& entry : central_dir) {
        out.write("\x50\x4b\x01\x02", 4);  // Signature
        unsigned short version_made = 20;
        out.write(reinterpret_cast<char*>(&version_made), 2);
        unsigned short version_needed = 20;
        out.write(reinterpret_cast<char*>(&version_needed), 2);
        unsigned short flags = 0;
        out.write(reinterpret_cast<char*>(&flags), 2);
        unsigned short method = 0;
        out.write(reinterpret_cast<char*>(&method), 2);
        unsigned short mod_time = 0;
        out.write(reinterpret_cast<char*>(&mod_time), 2);
        unsigned short mod_date = 0;
        out.write(reinterpret_cast<char*>(&mod_date), 2);
        out.write(reinterpret_cast<const char*>(&entry.crc), 4);
        out.write(reinterpret_cast<const char*>(&entry.size), 4);
        out.write(reinterpret_cast<const char*>(&entry.size), 4);
        unsigned short name_len = entry.name.size();
        out.write(reinterpret_cast<char*>(&name_len), 2);
        unsigned short extra_len = 0;
        out.write(reinterpret_cast<char*>(&extra_len), 2);
        unsigned short comment_len = 0;
        out.write(reinterpret_cast<char*>(&comment_len), 2);
        unsigned short disk_start = 0;
        out.write(reinterpret_cast<char*>(&disk_start), 2);
        unsigned short internal_attr = 0;
        out.write(reinterpret_cast<char*>(&internal_attr), 2);
        unsigned int external_attr = 0;
        out.write(reinterpret_cast<char*>(&external_attr), 4);
        out.write(reinterpret_cast<const char*>(&entry.offset), 4);
        out.write(entry.name.data(), entry.name.size());
        
        central_dir_size += 46 + entry.name.size();
    }
    
    // End of central directory
    out.write("\x50\x4b\x05\x06", 4);
    unsigned short disk_num = 0;
    out.write(reinterpret_cast<char*>(&disk_num), 2);
    out.write(reinterpret_cast<char*>(&disk_num), 2);
    unsigned short num_entries_disk = central_dir.size();
    out.write(reinterpret_cast<char*>(&num_entries_disk), 2);
    unsigned short num_entries_total = central_dir.size();
    out.write(reinterpret_cast<char*>(&num_entries_total), 2);
    out.write(reinterpret_cast<char*>(&central_dir_size), 4);
    out.write(reinterpret_cast<char*>(&central_dir_offset), 4);
    unsigned short comment_len = 0;
    out.write(reinterpret_cast<char*>(&comment_len), 2);
    
    out.close();
    return true;
}

bool XlsxWriter::save(const std::string& filename) {
    std::vector<std::pair<std::string, std::string>> files;
    
    files.push_back({"[Content_Types].xml", generateContentTypesXml()});
    files.push_back({"_rels/.rels", generateRelsXml()});
    files.push_back({"xl/workbook.xml", generateWorkbookXml()});
    files.push_back({"xl/_rels/workbook.xml.rels", generateWorkbookRelsXml()});
    
    for (size_t i = 0; i < sheets_.size(); ++i) {
        files.push_back({"xl/worksheets/sheet" + std::to_string(i + 1) + ".xml", 
                         generateSheetXml(sheets_[i].data, sheets_[i].col_names)});
    }
    
    return writeZip(filename, files);
}
