/**
 * Windows-safe file opening helpers.
 *
 * Problem: std::ifstream/ofstream constructed from a std::string interpret
 * the path using the system ANSI code page (GBK on Chinese Windows), while
 * command-line arguments and std::filesystem operate on UTF-8. A UTF-8
 * encoded Chinese path therefore fails to open through narrow streams even
 * though directory iteration finds the file ("Cannot open file ..." after
 * "Processing: <path>").
 *
 * Solution: open everything through wide paths. to_path() converts a narrow
 * string to std::filesystem::path by trying strict UTF-8 first and falling
 * back to the system ANSI code page, so both UTF-8 arguments (e.g. from a
 * run.bat saved as UTF-8 or chcp 65001) and ANSI/GBK arguments work.
 * Pure ASCII paths are unaffected.
 */
#pragma once

#include <string>
#include <fstream>
#include <filesystem>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fileutil {

// Convert a narrow string to a wide string using the given code page.
// With strict=true, invalid byte sequences fail and return an empty string.
inline std::wstring to_wide(const std::string& s, unsigned int codepage, bool strict) {
#ifdef _WIN32
    if (s.empty()) return std::wstring();
    DWORD flags = strict ? MB_ERR_INVALID_CHARS : 0;
    int n = MultiByteToWideChar(codepage, flags, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(codepage, flags, s.c_str(), (int)s.size(), &w[0], n);
    return w;
#else
    (void)codepage; (void)strict;
    return std::wstring(s.begin(), s.end());
#endif
}

// Interpret a narrow path string as UTF-8 if it is valid UTF-8, otherwise
// as the system ANSI code page.
inline std::filesystem::path to_path(const std::string& s) {
#ifdef _WIN32
    std::wstring w = to_wide(s, CP_UTF8, true);
    if (w.empty() && !s.empty()) {
        w = to_wide(s, CP_ACP, false);
    }
    return std::filesystem::path(w);
#else
    return std::filesystem::path(s);
#endif
}

// Open an input stream on a possibly non-ASCII path.
inline bool open_read(std::ifstream& f, const std::string& path,
                      std::ios::openmode mode = std::ios::in) {
    f.open(to_path(path), mode);
    return f.is_open();
}

// Open an output stream on a possibly non-ASCII path.
inline bool open_write(std::ofstream& f, const std::string& path,
                       std::ios::openmode mode = std::ios::out) {
    f.open(to_path(path), mode);
    return f.is_open();
}

} // namespace fileutil
