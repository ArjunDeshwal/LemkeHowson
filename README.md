# Lemke-Howson LCP Solver

A high-performance C++ implementation of the **Lemke-Howson algorithm** for computing Nash Equilibria in two-player bimatrix games via the **Linear Complementarity Problem (LCP)**.

## How It Works

### The Pipeline: Game → LCP → Pivoting → Nash Equilibrium

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Bimatrix Game   │────▶│  LCP Formulation  │────▶│  Lemke-Howson    │────▶│ Nash Equilibrium  │
│   (A, B matrices) │     │  (tableaux + labels)│   │  (pivot path)    │     │ (mixed strategies)│
└──────────────────┘     └──────────────────┘     └──────────────────┘     └──────────────────┘
```

### Step 1: The Game

A **bimatrix game** has two players, each with a set of strategies:
- **Player 1** (row player) has `m` strategies, **Player 2** (column player) has `n` strategies
- Matrix **A** (m×n): payoffs to Player 1
- Matrix **B** (m×n): payoffs to Player 2

A **Nash Equilibrium** is a pair of mixed strategies (probability distributions over pure strategies) where neither player can improve their payoff by unilaterally changing their strategy.

### Step 2: LCP Formulation

We translate the NE conditions into a **Linear Complementarity Problem**:

1. **Shift payoffs**: Ensure all entries are strictly positive (add a constant if needed)
2. **Build two tableaux** (one per player):
   - **Tableau 1** (Player 1): `r_i + Σ_j A'(i,j) · y_j = 1` for `i = 1..m`
   - **Tableau 2** (Player 2): `s_j + Σ_i B'(i,j) · x_i = 1` for `j = 1..n`
3. **Assign labels**: Labels `1..m` for P1's strategies, `m+1..m+n` for P2's
4. **Complementarity**: For each strategy k, either:
   - The strategy is played with probability 0 (slack variable is positive), OR
   - The expected payoff equals the game value (slack is zero)
   
   Never both. This is the `z_k · w_k = 0` constraint.

### Step 3: The Lemke-Howson Algorithm

The algorithm follows a **path on a polytope** by pivoting:

```
1. Start at the artificial equilibrium (all slacks = 1, all strategies = 0)
2. Drop a label k (choose which edge to follow)
3. REPEAT:
   a. Find the label's column in the appropriate tableau
   b. Minimum ratio test → find pivot row (ensures feasibility)
   c. Gauss-Jordan pivot (swap entering/leaving variable)
   d. If leaving label = originally dropped label → DONE!
   e. Otherwise, the leaving label enters the OTHER tableau
4. Recover the Nash equilibrium from final tableau values
```

**Key numerical techniques**:
- **Lexicographic tie-breaking** in the min-ratio test to prevent cycling from degeneracy
- **Epsilon-tolerant comparisons** (`|x| < 1e-10`) to handle floating-point drift
- **Row-major contiguous memory** for cache-efficient pivot operations

### Step 4: Equilibrium Recovery

After the algorithm converges:
- Read P1's strategy `x_i` from Tableau 2's basic variable values
- Read P2's strategy `y_j` from Tableau 1's basic variable values  
- Normalize to get probability distributions
- Verify: check that strategies are valid probabilities AND satisfy best-response conditions

## Project Structure

```
lemke-howson/
├── CMakeLists.txt                  # Build system (C++17, -O3 -march=native)
├── README.md                       # ← You are here
├── include/
│   ├── dense_matrix.hpp            # 1D contiguous row-major matrix
│   ├── sparse_matrix.hpp           # CSR sparse matrix
│   ├── tableau.hpp                 # Augmented tableau with pivoting
│   ├── game.hpp                    # BimatrixGame + NashEquilibrium
│   └── lemke_howson.hpp            # Core solver API
├── src/
│   ├── dense_matrix.cpp            # Cache-friendly row operations
│   ├── sparse_matrix.cpp           # CSR conversion + SpMV
│   ├── tableau.cpp                 # Gauss-Jordan pivot + min-ratio test
│   ├── game.cpp                    # Classic games + NE verification
│   ├── lemke_howson.cpp            # The algorithm: build tableaux → pivot → recover
│   └── main.cpp                    # CLI driver
├── tests/
│   └── test_solver.cpp             # 49 automated tests
└── benchmarks/
    └── bench_pivot.cpp             # Performance benchmarks
```

## Building

```bash
# Using g++ directly (no cmake needed)
mkdir -p build
g++ -std=c++17 -O3 -I include -o build/lcp_solver src/*.cpp
g++ -std=c++17 -O3 -I include -o build/test_solver src/dense_matrix.cpp src/sparse_matrix.cpp src/tableau.cpp src/game.cpp src/lemke_howson.cpp tests/test_solver.cpp
g++ -std=c++17 -O3 -I include -o build/bench_pivot src/dense_matrix.cpp src/sparse_matrix.cpp src/tableau.cpp src/game.cpp src/lemke_howson.cpp benchmarks/bench_pivot.cpp
```

Or with CMake:
```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## Running

```bash
# Solve classic games and display results
./build/lcp_solver

# Verbose mode: see every pivot step
./build/lcp_solver --verbose

# Run the test suite (49 tests)
./build/test_solver

# Performance benchmarks
./build/bench_pivot
```

## Test Results

| Game | Expected NE | Result | Status |
|------|------------|--------|--------|
| Matching Pennies (2×2) | (0.5, 0.5), (0.5, 0.5) | Exact match | ✓ |
| Prisoner's Dilemma (2×2) | (0, 1), (0, 1) — Defect | Exact match | ✓ |
| Battle of Sexes (2×2) | 2 pure + 1 mixed NE | Finds 2 distinct NE | ✓ |
| Rock-Paper-Scissors (3×3) | (⅓, ⅓, ⅓), (⅓, ⅓, ⅓) | Exact match | ✓ |
| Random 3×3 to 10×10 | Valid NE | Verified via best-response check | ✓ |

**Total: 49/49 tests pass**

## Performance

Dense pivot benchmarks on Apple Silicon:

| Matrix Size | Pivots/sec |
|------------|-----------|
| 10×10 | ~2.7M |
| 50×50 | ~382K |
| 100×100 | ~176K |
| 500×500 | ~13K |

CSR Sparse Mat-Vec (90% sparsity):

| Size | SpMV time |
|------|----------|
| 50 | 0.3 µs |
| 100 | 0.6 µs |
| 500 | 21 µs |
| 1000 | 77 µs |

## Architecture Highlights

### Dense Matrix (`dense_matrix.hpp/.cpp`)
- **1D contiguous memory** (`std::vector<double>`) — element `(i,j)` at `data_[i * cols + j]`
- Direct pointer arithmetic for row operations — avoids virtual dispatch and 2D array overhead
- Cache-line friendly: sequential access pattern during pivoting

### CSR Sparse Matrix (`sparse_matrix.hpp/.cpp`)
- Three-array **Compressed Sparse Row** format: `values[]`, `col_indices[]`, `row_ptrs[]`
- O(nnz) memory instead of O(n²) for sparse tableaux
- Sparse mat-vec multiply for large games where the tableau becomes sparse after many pivots

### Tableau (`tableau.hpp/.cpp`)
- Full **Gauss-Jordan elimination** pivot: scale pivot row, eliminate pivot column in all other rows
- **Lexicographic minimum ratio test**: prevents cycling caused by degenerate vertices
- Tracks basic/non-basic variable labels for the Lemke-Howson path

### Lemke-Howson Solver (`lemke_howson.hpp/.cpp`)
- Builds dual tableaux from shifted payoff matrices
- Follows the complementary pivoting path with alternating tableau pivots
- `solve_all()` tries all `m+n` starting labels to find multiple equilibria
- NE verification via best-response property check

## API Usage

```cpp
#include "lemke_howson.hpp"
using namespace lcp;

// Define a game
BimatrixGame game;
game.name = "My Game";
game.A = DenseMatrix(2, 2);  // P1 payoffs
game.B = DenseMatrix(2, 2);  // P2 payoffs
game.A(0,0) = 3; game.A(0,1) = 0;
game.A(1,0) = 5; game.A(1,1) = 1;
game.B(0,0) = 3; game.B(0,1) = 5;
game.B(1,0) = 0; game.B(1,1) = 1;

// Solve
auto [ne, stats] = solve(game);
ne.print();
std::cout << "Valid: " << ne.verify(game.A, game.B) << std::endl;

// Or find all equilibria
auto all_results = solve_all(game);
```

## References

- Lemke, C.E. & Howson, J.T. (1964). "Equilibrium Points of Bimatrix Games." *SIAM Journal on Applied Mathematics*
- Shapley, L.S. (1974). "A Note on the Lemke-Howson Algorithm." *Mathematical Programming Study*
- von Stengel, B. (2007). "Equilibrium Computation for Two-Player Games in Strategic and Extensive Form." Chapter in *Algorithmic Game Theory*
