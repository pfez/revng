//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <random>
#include <set>
#include <type_traits>
#include <vector>

#define BOOST_TEST_MODULE LazySmallBitVector
bool init_unit_test();
#include "boost/test/unit_test.hpp"

#include "revng/ADT/LazySmallBitVector.h"
#include "revng/UnitTestHelpers/UnitTestHelpers.h"

static const unsigned FirstLargeBit = sizeof(uintptr_t) * CHAR_BIT;

// The following types don't have a << operator
BOOST_TEST_DONT_PRINT_LOG_VALUE(LazySmallBitVector)
BOOST_TEST_DONT_PRINT_LOG_VALUE(std::vector<unsigned>)

BOOST_AUTO_TEST_CASE(TestEmpty) {
  LazySmallBitVector Empty;
  BOOST_TEST(Empty.isZero());
}

BOOST_AUTO_TEST_CASE(TestSetAndRead) {
  LazySmallBitVector BitVector;

  // Test small
  BitVector.set(0);
  BOOST_TEST(BitVector.requiredBits() == 1U);
  BOOST_TEST(BitVector[0] == true);
  BOOST_TEST(BitVector[1] == false);
  BOOST_TEST(BitVector[1000] == false);
  BOOST_TEST(BitVector.isSmall());
  BOOST_TEST(!BitVector.isZero());

  BitVector.unset(0);
  BOOST_TEST(BitVector.isZero());
  BitVector.set(0);

  // Test large
  BitVector.set(FirstLargeBit);
  BOOST_TEST(BitVector.requiredBits() == FirstLargeBit + 1);
  BOOST_TEST(BitVector[0] == true);
  BOOST_TEST(BitVector[1] == false);
  BOOST_TEST(BitVector[1000] == false);
  BOOST_TEST(BitVector[FirstLargeBit] == true);
  BOOST_TEST(!BitVector.isSmall());
  BOOST_TEST(!BitVector.isZero());

  BitVector.unset(FirstLargeBit);
  BOOST_TEST(BitVector[FirstLargeBit] == false);
}

BOOST_AUTO_TEST_CASE(TestReserve) {
  // Reserving what already fits has to be a no-op, and reserving more has to
  // leave the vector usable up to the requested size. The sizes around the
  // capacity of the inline storage used to abort inside alloc.
  for (unsigned Size = 0; Size < 200; ++Size) {
    LazySmallBitVector BitVector;
    BitVector.reserve(Size);
    BOOST_TEST(BitVector.isZero());

    if (Size != 0) {
      BitVector.set(Size - 1);
      BOOST_TEST(BitVector[Size - 1] == true);
      BOOST_TEST(BitVector.requiredBits() == Size);
    }
  }

  // Reserving on a vector that already holds something keeps its contents.
  LazySmallBitVector BitVector;
  BitVector.set(3);
  for (unsigned Size = 0; Size < 200; ++Size) {
    BitVector.reserve(Size);
    BOOST_TEST(BitVector[3] == true);
    BOOST_TEST(BitVector.requiredBits() == 4U);
  }
}

BOOST_AUTO_TEST_CASE(TestZero) {
  LazySmallBitVector BitVector;
  BitVector.set(0);
  BitVector.set(1);

  BitVector.zero(0, 1);
  BOOST_TEST(BitVector[0] == false);
  BOOST_TEST(!BitVector.isZero());

  BitVector.zero();
  BOOST_TEST(BitVector.isZero());
}

BOOST_AUTO_TEST_CASE(TestEquality) {
  LazySmallBitVector A;
  LazySmallBitVector B;

  // Test small
  A.set(1);
  BOOST_TEST(A != B);
  B.set(1);
  BOOST_REQUIRE_EQUAL(A, B);

  // Test large
  A.set(FirstLargeBit);
  BOOST_TEST(A != B);
  B.set(FirstLargeBit);
  BOOST_REQUIRE_EQUAL(A, B);

  // Test zero out
  A.zero();
  BOOST_TEST(A != B);
  B.zero();
  BOOST_REQUIRE_EQUAL(A, B);
}

BOOST_AUTO_TEST_CASE(TestBitwiseOperators) {
  // First loop iteration tests the small implementation, the second the large
  // one
  for (unsigned Start = 0; Start <= FirstLargeBit; Start += FirstLargeBit) {
    LazySmallBitVector A;
    LazySmallBitVector B;

    // Test and
    A.set(Start + 0);
    B = A;
    B.set(Start + 1);

    A &= B;
    BOOST_TEST(A.requiredBits() == Start + 1);
    BOOST_TEST(A[Start + 0] == true);

    A.zero();
    B.zero();

    A.set(Start + 0);
    B = A;
    B.set(Start + 1);

    B &= A;
    BOOST_REQUIRE_EQUAL(A, B);

    A.zero();
    B.zero();

    // Test or
    A.set(Start + 0);
    B = A;
    B.set(Start + 1);

    A |= B;
    BOOST_REQUIRE_EQUAL(A, B);

    A.zero();
    B.zero();

    // Test xor
    A.set(Start + 0);
    B = A;
    B.set(Start + 1);
    B.set(Start + 2);

    A ^= B;
    BOOST_TEST(A[Start + 0] == false);
    BOOST_TEST(A[Start + 1] == true);
    BOOST_TEST(A[Start + 2] == true);

    A.zero();
    B.zero();

    // Test shifts
    A.set(Start + 0);
    A <<= 1;
    BOOST_TEST(A[Start + 0] == false);
    BOOST_TEST(A[Start + 1] == true);
    A >>= 1;
    BOOST_TEST(A[Start + 0] == true);
    BOOST_TEST(A[Start + 1] == false);
  }
}

BOOST_AUTO_TEST_CASE(TestCopy) {
  for (unsigned Start = 0; Start <= FirstLargeBit; Start += FirstLargeBit) {
    LazySmallBitVector A;
    A.set(Start + 1);

    LazySmallBitVector B(A);
    BOOST_TEST(B[Start + 1] == true);

    LazySmallBitVector C = A;
    BOOST_TEST(C[Start + 1] == true);
  }
}

BOOST_AUTO_TEST_CASE(TestComparison) {
  LazySmallBitVector A;
  A.set(1);
  BOOST_TEST(not(A < A));

  LazySmallBitVector B;
  BOOST_TEST(B < A);

  B.set(2);
  BOOST_TEST(A < B);

  B.set(80);
  BOOST_TEST(A < B);
  BOOST_TEST(not(B < A));

  A.set(160);
  BOOST_TEST(B < A);
  BOOST_TEST(not(A < B));
}

#include "boost/iterator/transform_iterator.hpp"

BOOST_AUTO_TEST_CASE(TestIterator) {
  std::vector<unsigned> Results;

  // Test small implementation
  LazySmallBitVector A;
  A.set(0);
  A.set(16);

  std::copy(A.begin(), A.end(), std::back_inserter(Results));
  BOOST_REQUIRE_EQUAL(Results, (std::vector<unsigned>{ 0, 16 }));
  Results.clear();

  // Test empty
  A.zero();
  std::copy(A.begin(), A.end(), std::back_inserter(Results));
  BOOST_TEST(Results.empty());

  // Test large implementation
  A.set(0);
  A.set(1000);
  A.set(16);

  std::copy(A.begin(), A.end(), std::back_inserter(Results));
  BOOST_REQUIRE_EQUAL(Results, (std::vector<unsigned>{ 0, 16, 1000 }));
}

BOOST_AUTO_TEST_CASE(TestCopyAssignmentFromSmall) {
  // Assigning a small vector to a large one has to release its storage (a leak
  // would show up under valgrind)
  LazySmallBitVector A;
  A.set(500);
  LazySmallBitVector B;
  B.set(3);
  A = B;
  BOOST_TEST(A.isSmall());
  BOOST_TEST(A[500] == false);
  BOOST_TEST(A[3] == true);
  BOOST_REQUIRE_EQUAL(A, B);
}

BOOST_AUTO_TEST_CASE(TestCopyAssignmentFromSmallerLarge) {
  // Assigning a large vector to a larger one has to clear the bits of the
  // destination beyond the capacity of the source
  LazySmallBitVector A;
  A.set(500);
  LazySmallBitVector B;
  B.set(70);
  A = B;
  BOOST_TEST(A[500] == false);
  BOOST_TEST(A[70] == true);
  BOOST_REQUIRE_EQUAL(A, B);
}

BOOST_AUTO_TEST_CASE(TestSelfAssignment) {
  for (unsigned Start = 0; Start <= FirstLargeBit; Start += FirstLargeBit) {
    LazySmallBitVector A;
    A.set(Start + 1);

    // Go through a reference, to avoid warnings about self-assignment
    LazySmallBitVector &Alias = A;
    A = Alias;
    BOOST_TEST(A[Start + 1] == true);
    BOOST_TEST(A.requiredBits() == Start + 2);

    A = std::move(Alias);
    BOOST_TEST(A[Start + 1] == true);
    BOOST_TEST(A.requiredBits() == Start + 2);
  }
}

BOOST_AUTO_TEST_CASE(TestMoveIsNoexcept) {
  // Otherwise, containers copy their elements instead of moving them when they
  // grow
  static_assert(std::is_nothrow_move_constructible_v<LazySmallBitVector>);
  static_assert(std::is_nothrow_move_assignable_v<LazySmallBitVector>);
}

BOOST_AUTO_TEST_CASE(TestZeroWithinAWord) {
  // A range within a single word of a large vector
  LazySmallBitVector A;
  A.set(200);
  A.set(3);
  A.set(4);
  A.set(5);
  A.zero(3, 2);
  BOOST_TEST(A[3] == false);
  BOOST_TEST(A[4] == false);
  BOOST_TEST(A[5] == true);
  BOOST_TEST(A[200] == true);

  // A range across words of a large vector
  A.set(60);
  A.set(64);
  A.set(130);
  A.zero(60, 71);
  BOOST_TEST(A[5] == true);
  BOOST_TEST(A[60] == false);
  BOOST_TEST(A[64] == false);
  BOOST_TEST(A[130] == false);
  BOOST_TEST(A[200] == true);
}

BOOST_AUTO_TEST_CASE(TestZeroBeyondCapacity) {
  // A range going beyond the capacity, on a small and on a large vector
  LazySmallBitVector A;
  A.set(0);
  A.set(1);
  A.zero(1, 1000);
  BOOST_TEST(A[0] == true);
  BOOST_TEST(A[1] == false);

  LazySmallBitVector B;
  B.set(5);
  B.set(200);
  B.zero(100, 100000);
  BOOST_TEST(B[5] == true);
  BOOST_TEST(B[200] == false);
}

BOOST_AUTO_TEST_CASE(TestShiftLeftFillingSmall) {
  // Shifting a small vector left so that it needs exactly one bit more than
  // the small storage has
  LazySmallBitVector A;
  A.set(FirstLargeBit - 2);
  A <<= 1;
  BOOST_TEST(A[FirstLargeBit - 2] == false);
  BOOST_TEST(A[FirstLargeBit - 1] == true);
  BOOST_TEST(A.requiredBits() == FirstLargeBit);
}

BOOST_AUTO_TEST_CASE(TestShiftByWholeWords) {
  LazySmallBitVector A;
  A.set(1);
  A.set(100);
  A <<= FirstLargeBit;
  BOOST_TEST(A[1] == false);
  BOOST_TEST(A[1 + FirstLargeBit] == true);
  BOOST_TEST(A[100 + FirstLargeBit] == true);
  BOOST_TEST(A.requiredBits() == 101 + FirstLargeBit);

  A >>= FirstLargeBit;
  BOOST_TEST(A[1] == true);
  BOOST_TEST(A[100] == true);
  BOOST_TEST(A.requiredBits() == 101U);
}

BOOST_AUTO_TEST_CASE(TestShiftRightBeyondCapacity) {
  // The vector is infinite, so shifting right by any amount is fine
  LazySmallBitVector A;
  A.set(1);
  A >>= 100000;
  BOOST_TEST(A.isZero());

  LazySmallBitVector B;
  B.set(1);
  B.set(100);
  B >>= 100000;
  BOOST_TEST(B.isZero());
}

BOOST_AUTO_TEST_CASE(TestUnsetBits) {
  // First loop iteration tests the small implementation, the second the large
  // one
  for (unsigned Start = 0; Start <= FirstLargeBit; Start += FirstLargeBit) {
    LazySmallBitVector A;
    A.set(Start + 0);
    A.set(Start + 1);
    A.set(Start + 2);

    LazySmallBitVector B;
    B.set(Start + 1);
    B.set(1000);

    A.unset(B);
    BOOST_TEST(A[Start + 0] == true);
    BOOST_TEST(A[Start + 1] == false);
    BOOST_TEST(A[Start + 2] == true);
    BOOST_TEST(A[1000] == false);

    // Unsetting the bits of a vector from itself
    A.unset(A);
    BOOST_TEST(A.isZero());
  }
}

BOOST_AUTO_TEST_CASE(TestShiftRightByMoreThanAWord) {
  // Shifting a large vector right by more than a word leaves its top words
  // empty, which have to be zeroed
  LazySmallBitVector A;
  A.set(1);
  A.set(100);
  A >>= FirstLargeBit + 1;
  BOOST_TEST(A[1] == false);
  BOOST_TEST(A[100 - FirstLargeBit - 1] == true);
  BOOST_TEST(A.requiredBits() == 100 - FirstLargeBit);
}

namespace {

/// A trivially correct model of a LazySmallBitVector: the set of its bits
using Model = std::set<unsigned>;

std::vector<unsigned> bits(const LazySmallBitVector &Vector) {
  return std::vector<unsigned>(Vector.begin(), Vector.end());
}

std::vector<unsigned> bits(const Model &Vector) {
  return std::vector<unsigned>(Vector.begin(), Vector.end());
}

/// Compares two models as unsigned integers, like LazySmallBitVector does
bool isLess(const Model &LHS, const Model &RHS) {
  auto L = LHS.rbegin();
  auto R = RHS.rbegin();
  for (; L != LHS.rend() and R != RHS.rend(); ++L, ++R)
    if (*L != *R)
      return *L < *R;
  return L == LHS.rend() and R != RHS.rend();
}

} // namespace

BOOST_AUTO_TEST_CASE(TestRandomizedAgainstModel) {
  // A fixed seed, for reproducibility
  std::mt19937 Random(42);
  auto Pick = [&Random](unsigned Count) {
    return std::uniform_int_distribution<unsigned>(0, Count - 1)(Random);
  };

  // Bits go up to a few words, so that vectors move between the small and the
  // large representation, and large vectors have different capacities
  const unsigned Universe = 4 * FirstLargeBit;
  const unsigned VectorsCount = 4;
  std::vector<LazySmallBitVector> Vectors(VectorsCount);
  std::vector<Model> Models(VectorsCount);

  for (unsigned Step = 0; Step < 20000; ++Step) {
    unsigned Index = Pick(VectorsCount);
    unsigned OtherIndex = Pick(VectorsCount);
    LazySmallBitVector &Vector = Vectors[Index];
    Model &M = Models[Index];
    const LazySmallBitVector &Other = Vectors[OtherIndex];
    const Model &OtherM = Models[OtherIndex];
    unsigned Operation = Pick(13);

    switch (Operation) {
    case 0: {
      unsigned Bit = Pick(Universe);
      Vector.set(Bit);
      M.insert(Bit);
    } break;

    case 1: {
      unsigned Bit = Pick(Universe);
      Vector.unset(Bit);
      M.erase(Bit);
    } break;

    case 2: {
      unsigned From = Pick(Universe);
      unsigned Count = Pick(Universe);
      Vector.zero(From, Count);
      M.erase(M.lower_bound(From), M.lower_bound(From + Count));
    } break;

    case 3: {
      Vector = Other;
      M = OtherM;
    } break;

    case 4: {
      LazySmallBitVector Copy(Other);
      Model CopyM = OtherM;
      Vector = std::move(Copy);
      M = std::move(CopyM);
      BOOST_REQUIRE(Copy.isZero());
    } break;

    case 5: {
      Vector |= Other;
      M.insert(OtherM.begin(), OtherM.end());
    } break;

    case 6: {
      Vector &= Other;
      Model Result;
      for (unsigned Bit : M)
        if (OtherM.contains(Bit))
          Result.insert(Bit);
      M = Result;
    } break;

    case 7: {
      Vector ^= Other;
      Model Result;
      for (unsigned Bit : M)
        if (not OtherM.contains(Bit))
          Result.insert(Bit);
      for (unsigned Bit : OtherM)
        if (not M.contains(Bit))
          Result.insert(Bit);
      M = Result;
    } break;

    case 8: {
      Vector.unset(Other);
      // `Other` can be `Vector` itself
      Model ToUnset = OtherM;
      for (unsigned Bit : ToUnset)
        M.erase(Bit);
    } break;

    case 9: {
      // Keep the bits within twice the universe
      unsigned Highest = M.empty() ? 0 : *M.rbegin();
      unsigned Amount = Pick(2 * Universe - Highest);
      Vector <<= Amount;
      Model Result;
      for (unsigned Bit : M)
        Result.insert(Bit + Amount);
      M = Result;
    } break;

    case 10: {
      unsigned Amount = Pick(2 * Universe);
      Vector >>= Amount;
      Model Result;
      for (unsigned Bit : M)
        if (Bit >= Amount)
          Result.insert(Bit - Amount);
      M = Result;
    } break;

    case 11: {
      LazySmallBitVector Copy(Vector);
      BOOST_REQUIRE(bits(Copy) == bits(M));
    } break;

    case 12: {
      // Bring the bits back within the universe
      Vector.zero(Universe, 2 * Universe);
      M.erase(M.lower_bound(Universe), M.end());
    } break;
    }

    BOOST_TEST_INFO("step " << Step << ", operation " << Operation);
    BOOST_REQUIRE(bits(Vector) == bits(M));
    unsigned Required = M.empty() ? 0 : *M.rbegin() + 1;
    BOOST_REQUIRE(Vector.requiredBits() == Required);
    BOOST_REQUIRE(Vector.isZero() == M.empty());
    unsigned Probe = Pick(2 * Universe);
    BOOST_REQUIRE(Vector[Probe] == M.contains(Probe));
    BOOST_REQUIRE((Vector == Other) == (M == OtherM));
    BOOST_REQUIRE((Vector < Other) == isLess(M, OtherM));
    BOOST_REQUIRE((Other < Vector) == isLess(OtherM, M));
  }
}
