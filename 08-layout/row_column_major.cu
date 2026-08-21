#include <cassert>
#include <cute/layout.hpp>
#include <iomanip>
#include <iostream>

using namespace cute;

template <class Layout>
void print_offsets(char const* name, Layout const& layout) {
  std::cout << name << "\n";
  std::cout << "  layout: " << layout << "\n";
  std::cout << "  offset(row, col):\n";

  for (int row = 0; row < size<0>(layout); ++row) {
    std::cout << "    ";
    for (int col = 0; col < size<1>(layout); ++col) {
      std::cout << std::setw(3) << layout(row, col);
    }
    std::cout << '\n';
  }
  std::cout << '\n';
}

template <class Layout>
void print_storage_order(char const* name, Layout const& layout) {
  std::cout << name << " linear storage order:\n  ";

  for (int offset = 0; offset < size(layout); ++offset) {
    for (int row = 0; row < size<0>(layout); ++row) {
      for (int col = 0; col < size<1>(layout); ++col) {
        if (layout(row, col) == offset) {
          std::cout << offset << "->(" << row << ',' << col << ")  ";
        }
      }
    }
  }
  std::cout << "\n\n";
}

int main() {
  // A logical matrix with M rows and N columns.
  constexpr int M = 3;
  constexpr int N = 4;
  auto shape = make_shape(Int<M>{}, Int<N>{});

  // row_major(row, col) = row * N + col
  //
  // The column coordinate has stride 1, so moving across a row accesses
  // consecutive elements.
  auto row_major = make_layout(shape, make_stride(Int<N>{}, Int<1>{}));

  // column_major(row, col) = row + col * M
  //
  // The row coordinate has stride 1, so moving down a column accesses
  // consecutive elements.
  auto column_major = make_layout(shape, make_stride(Int<1>{}, Int<M>{}));

  print_offsets("Row-major", row_major);
  print_storage_order("Row-major", row_major);

  print_offsets("Column-major", column_major);
  print_storage_order("Column-major", column_major);

  // CuTe provides generators for the same two compact layouts:
  //   LayoutRight: rightmost mode (column) varies fastest -> row-major
  //   LayoutLeft:  leftmost mode (row) varies fastest   -> column-major
  auto row_major_generator = make_layout(shape, LayoutRight{});
  auto column_major_generator = make_layout(shape, LayoutLeft{});

  for (int row = 0; row < M; ++row) {
    for (int col = 0; col < N; ++col) {
      assert(row_major(row, col) == row * N + col);
      assert(column_major(row, col) == row + col * M);
      assert(row_major(row, col) == row_major_generator(row, col));
      assert(column_major(row, col) == column_major_generator(row, col));
    }
  }

  std::cout << "Checks passed:\n"
            << "  LayoutRight == explicit row-major stride (N, 1)\n"
            << "  LayoutLeft  == explicit column-major stride (1, M)\n";
}
