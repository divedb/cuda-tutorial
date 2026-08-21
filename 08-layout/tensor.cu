#include <cute/algorithm/tuple_algorithms.hpp>
#include <cute/layout.hpp>
#include <cute/tensor.hpp>
#include <iostream>

using namespace cute;

struct Multiply {
  template <class X, class Y>
  CUTE_HOST_DEVICE constexpr auto operator()(X x, Y y) const {
    return x * y;
  }
};

struct Sum {
  template <class... Ts>
  CUTE_HOST_DEVICE constexpr auto operator()(Ts... values) const {
    return (values + ...);
  }
};

struct KeepEven {
  template <class T>
  CUTE_HOST_DEVICE constexpr auto operator()(T x) const {
    if constexpr (T::value % 2 == 0) {
      return make_tuple(x);  // Keep: contribute one element.
    } else {
      return tuple<>{};  // Remove: contribute no elements.
    }
  }
};

static void LiftSliceDemo() {
  std::cout << "=== LiftSliceDemo ===" << std::endl;

  // The pattern and values have the same nested tuple structure.
  auto pattern = make_coord(_, 1, make_coord(_, 2));
  auto values = make_coord(10, 20, make_coord(30, 40));

  // "_" keeps the corresponding value, while an integer removes it.
  // Nested tuples are processed recursively:
  //
  //   lift_slice(_, 10)          -> tuple(10)
  //   lift_slice(1, 20)          -> tuple()
  //   lift_slice((_, 2), (30,40))-> tuple(30)
  //
  // The intermediate tuples are concatenated into tuple(10, 30).
  auto result = cute::detail::lift_slice(pattern, values);

  print("pattern = ");
  print(pattern);
  print("\nvalues  = ");
  print(values);
  print("\nresult  = ");
  print(result);
  print("\n");
}

static void FilterTupleDemo() {
  std::cout << "=== FilterTupleDemo ===" << std::endl;

  // Static values are used because filtering changes the result's C++ type.
  auto input = make_tuple(Int<1>{}, Int<2>{}, Int<3>{}, Int<4>{});
  auto evens = filter_tuple(input, KeepEven{});

  // KeepEven returns:
  //   tuple<>(), tuple(2), tuple<>(), tuple(4)
  // filter_tuple concatenates them into:
  //   tuple(2, 4)
  print("input = ");
  print(input);
  print("\nevens = ");
  print(evens);
  print("\n");
}

static void TransformApplyDemo() {
  std::cout << "=== TransformApplyDemo ===" << std::endl;

  auto a = make_tuple(1, 2, 3);
  auto b = make_tuple(4, 5, 6);

  // First, transform corresponding elements with multiply:
  //   (1, 4), (2, 5), (3, 6) -> 4, 10, 18
  //
  // Then, Sum{} is applied to all transformed results:
  //   4 + 10 + 18 -> 32
  auto dot_product = transform_apply(a, b, Multiply{}, Sum{});

  std::cout << "dot product = " << dot_product << std::endl;
}

static void SliceDemo() {
  std::cout << "=== SliceDemo ===" << std::endl;

  const int N = 36;
  std::vector<int> v;

  for (int i = 0; i < N; ++i) {
    v.push_back(2 * i);
  }

  Tensor t1 = make_tensor(v.data(), make_shape(4, 9));
  print_tensor(t1);

  auto l2 = t1.layout()(make_coord(1, _));
  print(l2);

  auto t2 = t1(make_coord(1, 3));
  // print_tensor(t2);
  print(t2);
}

static void TakeDemo() {
  std::cout << "=== TakeDemo ===" << std::endl;

  // The default layout is column-major:
  //   shape  = (4, 6)
  //   stride = (1, 4)
  int data[24];
  for (int i = 0; i < 24; ++i) {
    data[i] = i;
  }

  Tensor tensor = make_tensor(&data[0], make_shape(4, 6));

  // take<1, 2> keeps tensor modes in the half-open range [1, 2).
  // It keeps shape mode 1 (6) and stride mode 1 (4), producing (6):(4).
  // No data is copied and the tensor's original data pointer is retained.
  auto taken = take<0, 2>(tensor);

  print("tensor layout     = ");
  print(tensor.layout());
  print("\ntake<1, 2> layout = ");
  print(taken.layout());
  print("\ntake<1, 2> values = ");
  print_tensor(taken);

  // taken(j) addresses data[j * 4], so it is equivalent to tensor(0, j).
  print("taken(3)          = ");
  print(taken(3));
  print("\ntensor(0, 3)      = ");
  print(tensor(0, 3));
  print("\n\n");
}

static void FlattenDemo() {
  std::cout << "=== FlattenDemo ===" << std::endl;

  int data[24];
  for (int i = 0; i < 24; ++i) {
    data[i] = i;
  }

  // This tensor has two top-level modes, and each mode is hierarchical:
  //   shape  = ((2, 2), (3, 2))
  //   stride = ((1, 2), (4, 12))
  auto hierarchical_shape = make_shape(make_shape(2, 2), make_shape(3, 2));
  Tensor tensor = make_tensor(&data[0], make_layout(hierarchical_shape));

  // flatten removes the tuple hierarchy from both shape and stride.
  // It does not combine modes, copy data, or change the data pointer.
  auto flat = flatten(tensor);

  print("tensor layout  = ");
  print(tensor.layout());
  print("\nflatten layout = ");
  print(flat.layout());

  // The same element is addressed with a nested coordinate before flattening
  // and one coordinate per flat mode afterward.
  auto nested_coord = make_coord(make_coord(1, 0), make_coord(2, 1));
  print("\ntensor((1,0),(2,1)) = ");
  print(tensor(nested_coord));
  print("\nflat(1,0,2,1)        = ");
  print(flat(1, 0, 2, 1));
  print("\n\n");
}

static void CoalesceDemo() {
  std::cout << "=== CoalesceDemo ===" << std::endl;

  int data[96];
  for (int i = 0; i < 96; ++i) {
    data[i] = i;
  }

  // Adjacent modes can be combined when:
  //   next_stride == current_shape * current_stride
  // Here 2 == 2*1 and 6 == 3*2, so all three modes are contiguous.
  auto contiguous_layout =
      make_layout(make_shape(Int<2>{}, Int<3>{}, Int<4>{}),
                  make_stride(Int<1>{}, Int<2>{}, Int<6>{}));
  Tensor contiguous = make_tensor(&data[0], contiguous_layout);
  auto contiguous_coalesced = coalesce(contiguous);

  print("contiguous layout           = ");
  print(contiguous.layout());
  print("\ncoalesced contiguous layout = ");
  print(contiguous_coalesced.layout());

  // The first two modes cannot combine because 8 != 2*1. The last two
  // can combine because 24 == 3*8, producing (2,12):(1,8).
  auto gapped_layout = make_layout(make_shape(Int<2>{}, Int<3>{}, Int<4>{}),
                                   make_stride(Int<1>{}, Int<8>{}, Int<24>{}));
  Tensor gapped = make_tensor(&data[0], gapped_layout);
  auto gapped_coalesced = coalesce(gapped);

  print("\n\ngapped layout               = ");
  print(gapped.layout());
  print("\ncoalesced gapped layout     = ");
  print(gapped_coalesced.layout());

  // coalesce simplifies the layout but preserves its 1-D index mapping.
  print("\ngapped(7)                   = ");
  print(gapped(7));
  print("\ncoalesced_gapped(7)         = ");
  print(gapped_coalesced(7));
  print("\n\n");
}

static void LogicalDivideDemo() {
  std::cout << "=== LogicalDivideDemo ===" << std::endl;

  int data[24];
  for (int i = 0; i < 24; ++i) {
    data[i] = i;
  }

  Tensor tensor = make_tensor(&data[0], make_layout(Int<24>{}, Int<1>{}));

  // Divide the 24-element mode into tiles of 6 elements:
  //
  //   original coordinate: linear_index
  //   divided coordinate:  (element_in_tile, tile_index)
  //
  // The resulting shape is (6, 4) and its stride is (1, 6).
  auto divided = logical_divide(tensor, Int<6>{});

  print("tensor layout          = ");
  print(tensor.layout());
  print("\nlogical_divide layout = ");
  print(divided.layout());

  // Coordinate (2, 3) means element 2 in tile 3:
  //   linear_index = 2 + 3 * 6 = 20
  print("\ndivided(2, 3)         = ");
  print(divided(2, 3));
  print("\ntensor(20)            = ");
  print(tensor(20));

  // Fixing the tile-index mode selects one complete tile.
  auto tile_2 = divided(_, 2);
  print("\ntile 2 layout         = ");
  print(tile_2.layout());
  print("\ntile 2 values         = ");
  print_tensor(tile_2);
  print("\n");
}

static void ZippedDivideDemo() {
  std::cout << "=== ZippedDivideDemo ===" << std::endl;

  int data[8 * 12];
  for (int i = 0; i < 8 * 12; ++i) {
    data[i] = i;
  }

  Tensor tensor = make_tensor(&data[0], make_shape(Int<8>{}, Int<12>{}));
  auto tile_shape = make_shape(Int<2>{}, Int<3>{});

  // logical_divide keeps each original mode together:
  //   ((TileM, RestM), (TileN, RestN))
  auto logically_divided = logical_divide(tensor, tile_shape);

  // zipped_divide regroups the result into:
  //   ((TileM, TileN), (RestM, RestN))
  // The first mode describes one 2x3 tile; the second indexes the 4x4 tiles.
  auto zipped = zipped_divide(tensor, tile_shape);

  print("tensor layout         = ");
  print(tensor.layout());
  print("\nlogical_divide layout = ");
  print(logically_divided.layout());
  print("\nzipped_divide layout  = ");
  print(zipped.layout());

  // Select tile coordinate (2,1), while keeping both coordinates inside it.
  // Its origin in the original tensor is (2*2, 1*3) = (4,3).
  auto tile_2_1 = zipped(make_coord(_, _), make_coord(2, 1));
  print("\n\ntile (2,1) layout     = ");
  print(tile_2_1.layout());
  print("\ntile (2,1) values     =\n");
  print_tensor(tile_2_1);

  // Coordinate (1,2) within tile (2,1) maps to tensor(5,5).
  print("tile_2_1(1,2)         = ");
  print(tile_2_1(1, 2));
  print("\ntensor(5,5)           = ");
  print(tensor(5, 5));
  print("\n\n");
}

static void TiledDivideDemo() {
  std::cout << "=== TiledDivideDemo ===" << std::endl;

  int data[8 * 12];
  for (int i = 0; i < 8 * 12; ++i) {
    data[i] = i;
  }

  Tensor tensor = make_tensor(&data[0], make_shape(Int<8>{}, Int<12>{}));
  auto tile_shape = make_shape(Int<2>{}, Int<3>{});

  // tiled_divide arranges the modes as:
  //   ((TileM, TileN), RestM, RestN)
  //
  // Unlike zipped_divide, the two tile-index modes are not grouped together.
  // This makes a tile selectable as tiled(_, tile_m, tile_n).
  auto tiled = tiled_divide(tensor, tile_shape);

  print("tensor layout       = ");
  print(tensor.layout());
  print("\ntiled_divide layout = ");
  print(tiled.layout());

  // Select tile (2,1). Its origin is tensor(2*2, 1*3) = tensor(4,3).
  auto tile_2_1 = tiled(make_coord(_, _), 2, 1);
  print("\n\ntile (2,1) layout   = ");
  print(tile_2_1.layout());
  print("\ntile (2,1) values   =\n");
  print_tensor(tile_2_1);

  // Coordinate (1,2) within the tile maps to tensor(4+1, 3+2).
  print("tile_2_1(1,2)       = ");
  print(tile_2_1(1, 2));
  print("\ntensor(5,5)         = ");
  print(tensor(5, 5));
  print("\n\n");
}

static void LogicalProductDemo() {
  std::cout << "=== LogicalProductDemo ===" << std::endl;

  // "block" describes one four-element tile with offsets:
  //   block(0..3) -> 0, 4, 1, 5
  auto block = make_layout(make_shape(Int<2>{}, Int<2>{}),
                           make_stride(Int<4>{}, Int<1>{}));

  // "repetitions" requests six unique repetitions of the block.
  auto repetitions = make_layout(Int<6>{}, Int<1>{});

  // logical_product returns (Block, Rest). The first mode preserves the block;
  // the second mode describes where each unique block repetition begins.
  //
  // This is a Layout operation, not a Tensor operation: a product may increase
  // the required storage range (cosize), so CuTe does not provide a general
  // logical_product(Tensor, ...) overload.
  auto product = logical_product(block, repetitions);

  print("block layout         = ");
  print(block);
  print("\nrepetition layout    = ");
  print(repetitions);
  print("\nlogical_product      = ");
  print(product);
  print("\nproduct size         = ");
  print(size(product));
  print("\nproduct cosize       = ");
  print(cosize(product));
  print("\n");

  // product(block_element, repetition) returns the storage offset.
  // Each column below is one unique replication of the original block.
  for (int repetition = 0; repetition < 6; ++repetition) {
    std::cout << "repetition " << repetition << " offsets: ";
    for (int element = 0; element < 4; ++element) {
      std::cout << product(element, repetition) << " ";
    }
    std::cout << "\n";
  }
  std::cout << std::endl;
}

static void ComplementDemo() {
  std::cout << "=== ComplementDemo ===" << std::endl;

  // This four-element layout occupies offsets {0, 1, 4, 5}.
  auto block = make_layout(make_shape(Int<2>{}, Int<2>{}),
                           make_stride(Int<4>{}, Int<1>{}));
  constexpr int target_cosize = 24;

  // complement finds base offsets that replicate "block" without collisions
  // until the requested codomain size is covered.
  auto block_complement = complement(block, Int<target_cosize>{});

  print("step 1 - block layout              = ");
  print(block);
  print("\n         block offsets             = ");
  for (int i = 0; i < size(block); ++i) {
    std::cout << block(i) << " ";
  }

  // Offsets 2 and 3 are the first holes left by the block. Consequently, the
  // complement first adds a size-2 mode with stride 2. After offsets 0..7 are
  // covered, a size-3 mode with stride 8 reaches the target cosize of 24.
  print("\nstep 2 - first missing stride      = 2");
  print("\nstep 3 - cover groups at stride    = 8");
  print("\nstep 4 - complement layout         = ");
  print(block_complement);
  print("\n         complement/base offsets   = ");
  for (int i = 0; i < size(block_complement); ++i) {
    std::cout << block_complement(i) << " ";
  }
  print("\n");

  // Combining every block offset with every complement offset covers each
  // storage position [0, 24) exactly once.
  bool covered[target_cosize] = {};
  for (int repetition = 0; repetition < size(block_complement); ++repetition) {
    std::cout << "base " << block_complement(repetition) << " + block: ";
    for (int element = 0; element < size(block); ++element) {
      int offset = block_complement(repetition) + block(element);
      covered[offset] = true;
      std::cout << offset << " ";
    }
    std::cout << "\n";
  }

  bool covers_target = true;
  for (bool is_covered : covered) {
    covers_target = covers_target && is_covered;
  }
  std::cout << "covers every offset [0,24) once = "
            << (covers_target ? "true" : "false") << "\n\n";
}

int main() {
  Shape s1 = make_shape(2, 3, 4);
  print_shape(s1);

  // // 方式1
  // //
  // // Error:
  // // Tensor t1 = make_tensor<int>(make_shape(2, 3), make_stride(3, 1));
  // Tensor t1 = make_tensor<int>(make_shape(Int<2>{}, Int<3>{}),
  //                              make_stride(Int<3>{}, Int<1>{}));
  // print(t1);

  // auto l = make_layout(make_shape(2, 3));

  // // 方式2
  // //
  // std::vector<int> v(6);
  // Tensor t2 = make_tensor(v.data(), make_shape(2, 3));
  // print(t2);

  // int data[6] = {0, 1, 2, 3, 4, 5};
  // Tensor t3 = make_tensor(&data[0], make_shape(2, 3));
  // print(t3);

  // //
  // =============================================================================
  // // slice
  // //
  // =============================================================================
  // SliceDemo();
  // TransformApplyDemo();
  // FilterTupleDemo();
  // LiftSliceDemo();
  // TakeDemo();
  // FlattenDemo();
  // CoalesceDemo();
  // LogicalDivideDemo();
  // ZippedDivideDemo();
  // TiledDivideDemo();
  // ComplementDemo();
  // LogicalProductDemo();
}
