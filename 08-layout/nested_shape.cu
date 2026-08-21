#include <cassert>
#include <cute/layout.hpp>
#include <iostream>

using namespace cute;

int main() {
  // Logical structure:
  //
  //   mode 0: 4
  //   mode 1: (8, 12)
  //
  // The top-level rank is 2, while the second mode is itself rank 2.
  auto nested_shape = make_shape(_4{}, make_shape(_8{}, _12{}));

  // LayoutLeft makes the leftmost leaf mode contiguous. CuTe generates:
  //
  //   shape  = (4, (8, 12))
  //   stride = (1, (4, 32))
  //
  // Therefore:
  //
  //   offset(i, (j, k)) = i + j * 4 + k * 32
  auto nested_layout = make_layout(nested_shape, LayoutLeft{});

  std::cout << "Nested layout\n"
            << "  " << nested_layout << "\n"
            << "  top-level rank = " << rank(nested_layout) << "\n"
            << "  total size     = " << size(nested_layout) << "\n"
            << "  size of mode 0 = " << size<0>(nested_layout) << "\n"
            << "  size of mode 1 = " << size<1>(nested_layout) << "\n"
            << "  mode 1.0 size  = " << size<1, 0>(nested_layout) << "\n"
            << "  mode 1.1 size  = " << size<1, 1>(nested_layout) << "\n\n";

  int const i = 2;
  int const j = 3;
  int const k = 5;

  // The coordinate structure must be congruent with the Shape structure:
  //   Shape      = (4, (8, 12))
  //   Coordinate = (i, (j, k))
  auto nested_coord = make_coord(i, make_coord(j, k));

  // This is still the normal way to calculate the offset. Layout recursively
  // applies the nested strides; no special offset API is needed.
  int const layout_offset = nested_layout(i, j, k);
  int const manual_offset = i + j * 4 + k * 32;

  std::cout << "Coordinate: (" << i << ", (" << j << ", " << k << "))\n"
            << "layout(coordinate) = " << layout_offset << "\n"
            << "manual calculation = " << i << " + " << j << "*4 + " << k
            << "*32 = " << manual_offset << "\n\n";

  assert(layout_offset == manual_offset);

  // Flatten removes the coordinate hierarchy but preserves the address map.
  auto flat_layout = flatten(nested_layout);
  auto flat_coord = make_coord(i, j, k);
  int const flat_offset = flat_layout(flat_coord);

  std::cout << "Flattened layout\n"
            << "  " << flat_layout << "\n"
            << "  coordinate: (" << i << ", " << j << ", " << k << ")\n"
            << "  flat_layout(coordinate) = " << flat_offset << "\n\n";

  assert(flat_offset == layout_offset);

  // Show a few mappings. Only the logical coordinate representation changes:
  // nested (i, (j, k)) versus flat (i, j, k).
  std::cout << "Some nested coordinates and offsets:\n";
  for (int kk = 0; kk < 2; ++kk) {
    for (int jj = 0; jj < 3; ++jj) {
      auto coord = make_coord(1, make_coord(jj, kk));
      std::cout << "  (1, (" << jj << ", " << kk << ")) -> "
                << nested_layout(coord) << '\n';
    }
  }

  std::cout << "\nChecks passed: nested_layout(i, (j, k)) == "
               "flat_layout(i, j, k).\n";
}
