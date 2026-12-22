// Whole numbers of any size, stored in base 10**19.
#pragma once

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "multiply.hpp"

namespace ash {

// A growable limb array that keeps short numbers in place, with no allocation.
class Limbs {
public:
    static constexpr std::size_t IN_PLACE = 6;   // 114 digits

    Limbs() = default;
    explicit Limbs(std::size_t n) { resize_for_overwrite(n); }
    Limbs(const Limbs& o) : Limbs(o.size_) { copy(o); }
    Limbs(Limbs&& o) noexcept { take(o); }
    ~Limbs() { release(); }

    Limbs& operator=(const Limbs& o) {
        if (this != &o) {
            resize_for_overwrite(o.size_);
            copy(o);
        }
        return *this;
    }
    Limbs& operator=(Limbs&& o) noexcept {
        if (this != &o) {
            release();
            take(o);
        }
        return *this;
    }

    std::size_t size() const { return size_; }
    limb* data() { return data_; }
    const limb* data() const { return data_; }
    limb& operator[](std::size_t i) { return data_[i]; }
    limb operator[](std::size_t i) const { return data_[i]; }

    // The old contents may be lost.
    void resize_for_overwrite(std::size_t n) {
        if (n > capacity_) {
            limb* fresh = new limb[n];
            release();
            data_ = fresh;
            capacity_ = n;
        }
        size_ = n;
    }

    void shrink(std::size_t n) { size_ = n; }

private:
    void copy(const Limbs& o) {
        if (size_) std::memcpy(data_, o.data_, size_ * sizeof(limb));
    }
    void release() {
        if (data_ != small_) delete[] data_;
    }
    void take(Limbs& o) {   // this must own nothing
        size_ = o.size_;
        if (o.data_ == o.small_) {
            data_ = small_;
            capacity_ = IN_PLACE;
            copy(o);
        } else {
            data_ = o.data_;
            capacity_ = o.capacity_;
            o.data_ = o.small_;
            o.capacity_ = IN_PLACE;
        }
        o.size_ = 0;
    }

    limb* data_ = small_;
    std::size_t size_ = 0, capacity_ = IN_PLACE;
    limb small_[IN_PLACE];
};

// What to do with the digits past the ones that are kept: round to nearest, ties
// to even; round towards zero; or round away from zero.
enum class Cut { nearest, inwards, outwards };

struct DivideByZero : std::domain_error {
    explicit DivideByZero(const char* text = "division by zero") : std::domain_error(text) {}
};

class BigInt {
public:
    BigInt() = default;
    BigInt(long long x);
    static BigInt from_limb(limb x);
    static BigInt combine(const BigInt& x, limb a, const BigInt& y, limb b);   // |x| a + |y| b
    static BigInt from_limbs(const limb* x, std::size_t n);   // each below BASE

    // Digits with an optional sign and single underscores between digits.
    static BigInt parse(const char* text, std::size_t length);
    std::string str() const;

    // Binary words, lowest first.
    static BigInt from_words(const std::uint64_t* words, std::size_t n);

    bool is_zero() const { return mag_.size() == 0; }
    bool is_negative() const { return negative_; }
    bool is_odd() const { return !is_zero() && mag_[0] % 2; }
    std::size_t size() const { return mag_.size(); }
    limb operator[](std::size_t i) const { return mag_[i]; }
    std::size_t digits() const;                  // decimal digits; 0 has none

    BigInt operator-() const&;
    BigInt operator-() &&;
    BigInt abs() const { return negative_ ? -*this : *this; }

    friend BigInt operator+(const BigInt& a, const BigInt& b) { return add(a, b, b.negative_); }
    friend BigInt operator-(const BigInt& a, const BigInt& b) { return add(a, b, !b.negative_); }
    friend BigInt operator*(const BigInt& a, const BigInt& b) {
        return multiply(a, b, Method::automatic);
    }
    static BigInt multiply(const BigInt& a, const BigInt& b, Method method);
    // a * b without its lowest n limbs.
    static BigInt multiply_drop(const BigInt& a, const BigInt& b, std::size_t n);

    // Rounds down, like Python: the remainder has the sign of b.
    static std::pair<BigInt, BigInt> divmod(const BigInt& a, const BigInt& b);

    // Rounds towards zero.
    BigInt over(limb b) const;

    static int compare(const BigInt& a, const BigInt& b);

    BigInt power(unsigned long long n) const;
    BigInt isqrt() const;                        // floor of the square root

    // floor(|x| / BASE**n) and |x| mod BASE**n, with the sign of x kept.
    BigInt drop_limbs(std::size_t n) const { return slice(n, size()); }
    BigInt low_limbs(std::size_t n) const { return slice(0, n); }
    BigInt slice(std::size_t from, std::size_t to) const;
    BigInt raise_limbs(std::size_t n) const;     // x * BASE**n

    BigInt raise_digits(std::size_t n) const;    // x * 10**n

    // Round to p >= 1 significant digits, and take off the limbs at the end that
    // are zero. Returns how many limbs were taken off. more says that the true
    // value is slightly further from zero than this one, which must then have
    // more than p digits.
    std::size_t round_digits(std::size_t p, bool more = false, Cut how = Cut::nearest);
    std::size_t strip();                         // only take off the zeros

    // |x| modulo 2**61 - 1, which is what Python's hash() is built on.
    std::uint64_t hash_magnitude() const;

private:
    static BigInt add(const BigInt& a, const BigInt& b, bool b_negative);
    static int compare_magnitudes(const BigInt& a, const BigInt& b);
    static std::pair<BigInt, BigInt> divide(const BigInt& a, const BigInt& b);
    static std::pair<BigInt, BigInt> divide_small(const BigInt& a, limb b);
    static std::pair<BigInt, BigInt> divide_schoolbook(const BigInt& a, const BigInt& b);
    static std::pair<BigInt, BigInt> divide_newton(const BigInt& a, const BigInt& b);
    static BigInt reciprocal(const BigInt& b);
    void trim();

    Limbs mag_;               // no leading zero limbs
    bool negative_ = false;   // never true for 0
};

}  // namespace ash
