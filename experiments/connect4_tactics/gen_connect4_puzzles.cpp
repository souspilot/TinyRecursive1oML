// Fast exact bitboard Connect-4 forced-win tactical puzzle generator (C++17).
// Generates canonical (active-player = 1, opponent = 2, empty = 0) 7x6 Connect-4
// puzzles with exact minimax Principal Variation (PV) up to 9 plies:
//   - train splits: forced win in 1, 3, or 5 plies (<= 5 plies)
//   - OOD splits  : forced win in 7 plies (winIn4) or 9 plies (winIn5)
//
// Compile: g++ -O3 -std=c++17 -pthread gen_connect4_puzzles.cpp -o gen_connect4_puzzles

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

static constexpr int WIDTH = 7;
static constexpr int HEIGHT = 6;
static constexpr int H1 = HEIGHT + 1;  // 7 bits per column (6 cells + 1 sentinel)
static constexpr int MOVE_ORDER[WIDTH] = {3, 2, 4, 1, 5, 0, 6};

struct Position {
    uint64_t current = 0;  // bitmask of active player's stones
    uint64_t mask = 0;     // bitmask of all stones
    int moves = 0;

    static inline uint64_t top_mask(int col) { return (uint64_t(1) << (HEIGHT - 1)) << (col * H1); }
    static inline uint64_t bottom_mask(int col) { return uint64_t(1) << (col * H1); }
    static inline uint64_t col_mask(int col) { return ((uint64_t(1) << HEIGHT) - 1) << (col * H1); }

    inline bool can_play(int col) const { return (mask & top_mask(col)) == 0; }

    inline void play(int col) {
        current ^= mask;
        mask |= mask + bottom_mask(col);
        moves++;
    }

    static inline bool alignment(uint64_t pos) {
        // Horizontal
        uint64_t m = pos & (pos >> H1);
        if (m & (m >> (2 * H1))) return true;
        // Diagonal 1
        m = pos & (pos >> (H1 - 1));
        if (m & (m >> (2 * (H1 - 1)))) return true;
        // Diagonal 2
        m = pos & (pos >> (H1 + 1));
        if (m & (m >> (2 * (H1 + 1)))) return true;
        // Vertical
        m = pos & (pos >> 1);
        if (m & (m >> 2)) return true;
        return false;
    }

    inline bool is_winning_move(int col) const {
        uint64_t pos = current | ((mask + bottom_mask(col)) & col_mask(col));
        return alignment(pos);
    }

    inline uint64_t key() const { return current + mask; }
};

struct TTEntry {
    uint64_t key = 0;
    int8_t score = 0;
    int8_t depth = -1;
    uint8_t flag = 0;  // 0=empty, 1=exact, 2=lower, 3=upper
    int8_t best_col = -1;
};

class BoundedSolver {
public:
    static constexpr size_t TT_SIZE = 1 << 19;  // ~8MB per thread
    static constexpr size_t TT_MASK = TT_SIZE - 1;
    std::vector<TTEntry> tt;

    BoundedSolver() : tt(TT_SIZE) {}

    void clear_tt() {
        for (auto &e : tt) {
            e.flag = 0;
            e.depth = -1;
        }
    }

    // Returns score in [-100, +100]:
    //   +100 - plies_to_win if active player has forced win within `depth` plies
    //   -(100 - plies_to_loss) if active player is forced to lose within `depth` plies
    //   0 if neither player has a forced win within `depth` plies
    int negamax(const Position &pos, int depth, int alpha, int beta, int &best_move_out) {
        best_move_out = -1;
        if (pos.moves == WIDTH * HEIGHT || depth <= 0) return 0;

        // Immediate winning move in 1 ply
        for (int i = 0; i < WIDTH; ++i) {
            int col = MOVE_ORDER[i];
            if (pos.can_play(col) && pos.is_winning_move(col)) {
                best_move_out = col;
                return 100;  // win in 1 ply from here
            }
        }
        if (depth == 1) return 0;

        uint64_t k = pos.key();
        TTEntry &entry = tt[k & TT_MASK];
        int orig_alpha = alpha;
        if (entry.flag != 0 && entry.key == k && entry.depth >= depth) {
            best_move_out = entry.best_col;
            if (entry.flag == 1) return entry.score;
            if (entry.flag == 2) alpha = std::max(alpha, (int)entry.score);
            else if (entry.flag == 3) beta = std::min(beta, (int)entry.score);
            if (alpha >= beta) return entry.score;
        }

        // Order TT best move first
        int order[WIDTH];
        int n_moves = 0;
        int tt_move = -1;
        if (entry.flag != 0 && entry.key == k && entry.best_col >= 0 && pos.can_play(entry.best_col)) {
            tt_move = entry.best_col;
            order[n_moves++] = tt_move;
        }
        for (int i = 0; i < WIDTH; ++i) {
            int col = MOVE_ORDER[i];
            if (pos.can_play(col) && col != tt_move) {
                order[n_moves++] = col;
            }
        }

        int best_val = -1000;
        int best_col = order[0];
        for (int i = 0; i < n_moves; ++i) {
            int col = order[i];
            Position nxt = pos;
            nxt.play(col);
            int child_best = -1;
            int child_score = negamax(nxt, depth - 1, -beta, -alpha, child_best);
            // Decay winning/losing distance by 1 ply
            int val = 0;
            if (child_score > 0) val = -(child_score - 1);
            else if (child_score < 0) val = -(child_score + 1);

            if (val > best_val) {
                best_val = val;
                best_col = col;
            }
            if (val > alpha) alpha = val;
            if (alpha >= beta) break;
        }

        best_move_out = best_col;
        entry.key = k;
        entry.score = (int8_t)best_val;
        entry.depth = (int8_t)depth;
        entry.best_col = (int8_t)best_col;
        if (best_val <= orig_alpha) entry.flag = 3;
        else if (best_val >= beta) entry.flag = 2;
        else entry.flag = 1;
        return best_val;
    }

    // Extract exact optimal PV of length `win_plies` (odd: 1, 3, 5, 7, 9).
    bool extract_pv(const Position &root, int win_plies, int pv_out[9]) {
        for (int i = 0; i < 9; ++i) pv_out[i] = -1;
        Position cur = root;
        for (int p = 0; p < win_plies; ++p) {
            int rem = win_plies - p;
            int bm = -1;
            int sc = negamax(cur, rem, -101, 101, bm);
            if (bm < 0 || !cur.can_play(bm)) return false;
            if (p % 2 == 0) {
                // Active solver must have exact win in `rem` plies (score = 101 - rem)
                if (sc != 101 - rem) return false;
            } else {
                // Opponent delays loss as long as possible (score = -(101 - rem))
                if (sc != -(101 - rem)) return false;
            }
            pv_out[p] = bm;
            if (cur.is_winning_move(bm)) {
                return (p == win_plies - 1);
            }
            cur.play(bm);
        }
        return false;
    }
};

struct PuzzleRecord {
    uint64_t key;
    uint8_t board[42];  // row-major [r * 7 + c], r=0 bottom..5 top; 0=empty, 1=active, 2=opponent
    int8_t pv[9];
    uint8_t win_plies;
};

static void encode_board(const Position &pos, uint8_t out[42]) {
    uint64_t opp = pos.mask ^ pos.current;
    for (int c = 0; c < WIDTH; ++c) {
        for (int r = 0; r < HEIGHT; ++r) {
            uint64_t bit = uint64_t(1) << (c * H1 + r);
            uint8_t v = 0;
            if (pos.current & bit) v = 1;
            else if (opp & bit) v = 2;
            out[r * WIDTH + c] = v;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 8) {
        std::cerr << "Usage: gen_connect4_puzzles <out_bin> <n_p1> <n_p3> <n_p5> <n_p7> <n_p9> <threads> [seed]\n";
        return 1;
    }
    std::string out_path = argv[1];
    int targets[10] = {0};
    targets[1] = std::stoi(argv[2]);
    targets[3] = std::stoi(argv[3]);
    targets[5] = std::stoi(argv[4]);
    targets[7] = std::stoi(argv[5]);
    targets[9] = std::stoi(argv[6]);
    int n_threads = std::max(1, std::stoi(argv[7]));
    uint64_t base_seed = (argc >= 9) ? std::stoull(argv[8]) : 42ULL;

    std::atomic<int> counts[10];
    for (int i = 0; i < 10; ++i) counts[i].store(0);

    std::mutex mtx;
    std::unordered_set<uint64_t> seen;
    std::vector<PuzzleRecord> all_records;
    int total_target = targets[1] + targets[3] + targets[5] + targets[7] + targets[9];
    all_records.reserve(total_target);

    auto worker = [&](int tid) {
        std::mt19937_64 rng(base_seed * 1000003ULL + uint64_t(tid) * 97ULL + 13ULL);
        BoundedSolver solver;
        int iter = 0;
        while (true) {
            bool done = true;
            for (int k : {1, 3, 5, 7, 9}) {
                if (counts[k].load(std::memory_order_relaxed) < targets[k]) {
                    done = false;
                    break;
                }
            }
            if (done) break;

            if ((++iter & 255) == 0) solver.clear_tt();

            // Generate a non-terminal tactical position at ply 10..28
            Position pos;
            int n_rand = 10 + int(rng() % 19);
            bool terminal = false;
            for (int step = 0; step < n_rand; ++step) {
                int legal[WIDTH], nl = 0;
                int non_win[WIDTH], nnw = 0;
                for (int c = 0; c < WIDTH; ++c) {
                    if (pos.can_play(c)) {
                        legal[nl++] = c;
                        if (!pos.is_winning_move(c)) non_win[nnw++] = c;
                    }
                }
                if (nl == 0) { terminal = true; break; }
                // Avoid immediate wins during random prefix so we reach deeper tactics
                int chosen = (nnw > 0) ? non_win[rng() % nnw] : legal[rng() % nl];
                if (pos.is_winning_move(chosen)) { terminal = true; break; }
                pos.play(chosen);
            }
            if (terminal) continue;

            // Determine max needed depth
            int max_d = 1;
            for (int k : {9, 7, 5, 3, 1}) {
                if (counts[k].load(std::memory_order_relaxed) < targets[k]) {
                    max_d = k;
                    break;
                }
            }

            // Iterative deepening up to max_d to find EXACT shortest forced win
            int found_plies = -1;
            for (int d = 1; d <= max_d; d += 2) {
                int bm = -1;
                int sc = solver.negamax(pos, d, -101, 101, bm);
                if (sc > 0) {
                    found_plies = 101 - sc;
                    break;
                }
                if (sc < 0) {
                    // Opponent has a forced win; skip
                    found_plies = -1;
                    break;
                }
            }
            if (found_plies < 1 || found_plies > 9 || (found_plies % 2 == 0)) continue;
            if (counts[found_plies].load(std::memory_order_relaxed) >= targets[found_plies]) continue;

            int pv[9];
            if (!solver.extract_pv(pos, found_plies, pv)) continue;

            PuzzleRecord rec;
            rec.key = pos.key();
            encode_board(pos, rec.board);
            for (int i = 0; i < 9; ++i) rec.pv[i] = (int8_t)pv[i];
            rec.win_plies = (uint8_t)found_plies;

            std::lock_guard<std::mutex> lk(mtx);
            if (counts[found_plies].load(std::memory_order_relaxed) >= targets[found_plies]) continue;
            if (seen.insert(rec.key).second) {
                all_records.push_back(rec);
                int now = counts[found_plies].fetch_add(1) + 1;
                if (all_records.size() % 10000 == 0) {
                    std::cout << "  [Gen] total=" << all_records.size() << "/" << total_target
                              << " (p1=" << counts[1] << " p3=" << counts[3]
                              << " p5=" << counts[5] << " p7=" << counts[7]
                              << " p9=" << counts[9] << ")" << std::endl;
                }
                (void)now;
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto &th : pool) th.join();

    std::ofstream ofs(out_path, std::ios::binary);
    uint32_t n_rec = (uint32_t)all_records.size();
    ofs.write(reinterpret_cast<const char *>(&n_rec), sizeof(n_rec));
    for (const auto &r : all_records) {
        ofs.write(reinterpret_cast<const char *>(r.board), 42);
        ofs.write(reinterpret_cast<const char *>(r.pv), 9);
        ofs.write(reinterpret_cast<const char *>(&r.win_plies), 1);
    }
    ofs.close();
    std::cout << "[Gen] Wrote " << n_rec << " unique Connect-4 puzzles to " << out_path << std::endl;
    return 0;
}
