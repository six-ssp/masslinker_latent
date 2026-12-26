#include "data_loader.h"
#include <cmath>
#include <iostream>

int main() {
    // A narrow window distinguishes the proton from a neutral hydrogen atom.
    const std::vector<Compound> original{{"A", 99.9999, 100.0001}, {"B", 399.998, 400.002}};
    for (const std::string mode : {"positive", "negative", "neutral"}) {
        auto shifted = original;
        DataLoader::adjust_mz_for_polarity(shifted, mode);
        const double shift = mode == "positive" ? 1.0072764665789 :
                             mode == "negative" ? -1.0072764665789 : 0.0;
        for (size_t i = 0; i < original.size(); ++i) {
            if (shifted[i].id != original[i].id ||
                std::abs(shifted[i].mz_min - original[i].mz_min - shift) > 1e-12 ||
                std::abs(shifted[i].mz_max - original[i].mz_max - shift) > 1e-12) {
                std::cerr << "Incorrect window shift for " << mode << '\n';
                return 1;
            }
        }
        const auto hit = [&](double mz) { return shifted[0].mz_min < mz && mz < shifted[0].mz_max; };
        if (!hit(100.0 + shift) || hit(101.007825) || hit(98.992175)) return 2;
    }
    return 0;
}
