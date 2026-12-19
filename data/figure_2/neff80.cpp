// Exact 80%-identity neighbor counts on query-column alignments (Figure 2a-b, Figure 3d).
//
// Compile:
//   g++ -O3 -std=c++17 -fopenmp neff80.cpp -o neff80
//
// Input TSV (no header): <membership_mask>\t<aligned_row>
//   membership_mask: 1 = natural only, 2 = designed only, 3 = both.
// Identity = identical non-gap characters / columns non-gap in either row.
// Two rows are neighbors iff 5 * identical >= 4 * either (exact >= 0.80).
// Every pair is evaluated exactly with no clustering or approximate candidate search.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using Word = std::uint64_t;
using Block = std::array<Word, 6>; // occupancy bitmask + five 1-bit residue-code planes

struct Row {
    int mask = 0;
    int occupied = 0;
    std::vector<Block> blocks;
};

bool similar(const Row& a, const Row& b) {
    if (5LL * std::min(a.occupied, b.occupied) <
        4LL * std::max(a.occupied, b.occupied)) return false;
    int identical = 0, either = 0;
    for (std::size_t k = 0; k < a.blocks.size(); ++k) {
        const auto& x = a.blocks[k];
        const auto& y = b.blocks[k];
        const Word differences = (x[1] ^ y[1]) | (x[2] ^ y[2]) |
            (x[3] ^ y[3]) | (x[4] ^ y[4]) | (x[5] ^ y[5]);
        identical += __builtin_popcountll(~differences & x[0] & y[0]);
        either += __builtin_popcountll(x[0] | y[0]);
    }
    return either > 0 && 5LL * identical >= 4LL * either;
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: neff80 input.tsv threads");
        const int threads = std::stoi(argv[2]);
        if (threads < 1) throw std::runtime_error("threads must be >= 1");

        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("Cannot open alignment input");

        const std::string alphabet = "ACDEFGHIKLMNPQRSTVWYXBZJUO";
        std::vector<Row> rows;
        std::string line;
        std::size_t length = 0;
        while (std::getline(input, line)) {
            if (line.size() < 3 || line[1] != '\t')
                throw std::runtime_error("Malformed membership alignment row");
            Row row;
            row.mask = line[0] - '0';
            if (row.mask < 1 || row.mask > 3)
                throw std::runtime_error("Invalid source membership mask (expected 1, 2, or 3)");
            const auto sequence = line.substr(2);
            if (rows.empty()) length = sequence.size();
            if (sequence.size() != length || length == 0)
                throw std::runtime_error("Unequal or empty alignment length");
            row.blocks.resize((length + 63) / 64, Block{});
            for (std::size_t p = 0; p < length; ++p) {
                if (sequence[p] == '-') continue;
                const auto found = alphabet.find(sequence[p]);
                if (found == std::string::npos)
                    throw std::runtime_error("Unsupported aligned residue");
                const unsigned code = static_cast<unsigned>(found + 1);
                const Word bit = Word(1) << (p % 64);
                auto& block = row.blocks[p / 64];
                block[0] |= bit;
                for (int plane = 0; plane < 5; ++plane)
                    if ((code >> plane) & 1) block[plane + 1] |= bit;
                ++row.occupied;
            }
            if (!row.occupied) throw std::runtime_error("All-gap alignment row");
            rows.push_back(std::move(row));
        }
        if (rows.empty()) throw std::runtime_error("Empty alignment");

        const std::size_t n = rows.size();
        // Thread-private counters avoid atomics and an O(n^2) neighbor matrix.
        std::vector<std::vector<std::uint32_t>> counts(
            threads, std::vector<std::uint32_t>(3 * n, 0));
        for (std::size_t i = 0; i < n; ++i) {
            counts[0][i] = (rows[i].mask & 1) != 0;
            counts[0][n + i] = (rows[i].mask & 2) != 0;
            counts[0][2 * n + i] = 1;
        }
        omp_set_dynamic(0);
        #pragma omp parallel num_threads(threads)
        {
            auto& local = counts[omp_get_thread_num()];
            #pragma omp for schedule(dynamic, 32)
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    if (!similar(rows[i], rows[j])) continue;
                    const int common = rows[i].mask & rows[j].mask;
                    if (common & 1) { ++local[i]; ++local[j]; }
                    if (common & 2) { ++local[n + i]; ++local[n + j]; }
                    ++local[2 * n + i]; ++local[2 * n + j];
                }
            }
        }

        std::cout << "row\tnatural\tdesigned\tcombined\n";
        for (std::size_t i = 0; i < n; ++i) {
            std::cout << i;
            for (int arm = 0; arm < 3; ++arm) {
                std::uint64_t total = 0;
                for (int t = 0; t < threads; ++t) total += counts[t][arm * n + i];
                std::cout << '\t' << total;
            }
            std::cout << '\n';
        }
        std::cerr << "Exact pairs=" << n * (n - 1) / 2 << " rows=" << n
                  << " length=" << length << " threads=" << threads << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
