// Demonstrates that a reference parameter prevents array-to-pointer decay,
// while a by-value parameter allows it. This is why cute::make_tensor(iter, ...)
// deduces Iterator = int[6] when given a raw C-array (causing compile errors),
// but deduces Iterator = int* when given std::vector::data() or an explicit pointer.
//
// Build: g++ -std=c++17 array_decay.cpp -o array_decay

#include <typeinfo>
#include <iostream>

template <class T> void by_value(T)            { std::cout << "by value        : T = " << typeid(T).name() << ", sizeof(T) = " << sizeof(T) << "\n"; }
template <class T> void by_const_ref(T const&) { std::cout << "by const ref    : T = " << typeid(T).name() << ", sizeof(T) = " << sizeof(T) << "\n"; }
template <class T> void by_ref(T&)             { std::cout << "by non-const ref: T = " << typeid(T).name() << ", sizeof(T) = " << sizeof(T) << "\n"; }

int main() {
  int data[6];
  std::cout << "original array  : sizeof = " << sizeof(data) << "\n\n";
  by_value(data);
  by_const_ref(data);
  by_ref(data);
}
