// Compare parsed scans to the original mzData arrays. No encoder or weights.
#include "mzxml_parser.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const auto scans = MzXMLParser::parse(argv[1]);
    std::ifstream input(argv[2], std::ios::binary);
    if (!input || scans.size() < 2) return 2;
    for (const auto& scan : scans) {
        double seconds;
        std::uint32_t n;
        if (!input.read(reinterpret_cast<char*>(&seconds), sizeof(seconds)) ||
            !input.read(reinterpret_cast<char*>(&n), sizeof(n)) ||
            n != scan.peaks.size() ||
            std::memcmp(&seconds, &scan.retention_time, sizeof(seconds))) return 3;
        // Empty scans still consume one reference time and count, but no arrays.
        if (n == 0) continue;
        std::vector<double> mz(n);
        std::vector<float> intensity(n);
        if (!input.read(reinterpret_cast<char*>(mz.data()), n * sizeof(double)) ||
            !input.read(reinterpret_cast<char*>(intensity.data()), n * sizeof(float))) return 4;
        for (std::size_t i = 0; i < n; ++i) {
            const auto& peak = scan.peaks[i];
            const double expected = intensity[i];
            if (std::memcmp(&peak.first, &mz[i], sizeof(double)) ||
                std::memcmp(&peak.second, &expected, sizeof(double))) return 5;
        }
    }
    return input.peek() == std::char_traits<char>::eof() ? 0 : 6;
}
