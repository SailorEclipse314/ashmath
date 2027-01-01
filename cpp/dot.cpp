#include "dot.hpp"

#include <algorithm>
#include <climits>

namespace ash {

void Strip::reset(std::size_t count, std::size_t width) {
    items_.assign(count, Item());
    block_.assign(count * width, 0);
    long_.clear();
    width_ = width;
    used_ = 0;
    even_ = empty_ = true;
}

// Put x into the block with the same k as the others, if there is room for that.
bool Strip::line_up(std::size_t i, const Real& x) {
    long long k = x.k.clamp();
    std::size_t n = x.m.size();
    if (empty_) k_ = k;
    if (k < k_) {                               // move the others up
        if ((unsigned long long)(k_ - k) > width_ || used_ + (std::size_t)(k_ - k) > width_) return false;
        std::size_t by = (std::size_t)(k_ - k);
        for (std::size_t j = 0; j < items_.size(); j++) {
            if (!items_[j].n) continue;
            limb* at = &block_[j * width_];
            std::copy_backward(at, at + used_, at + used_ + by);
            std::fill(at, at + by, 0);
            items_[j].at += by;
        }
        used_ += by;
        k_ = k;
    }
    if ((unsigned long long)(k - k_) > width_ || (std::size_t)(k - k_) + n > width_) return false;
    std::size_t by = (std::size_t)(k - k_);
    limb* at = &block_[i * width_] + by;
    for (std::size_t j = 0; j < n; j++) at[j] = x.m[j];
    items_[i].at = at;
    used_ = std::max(used_, by + n);
    return true;
}

void Strip::set(std::size_t i, const Real& x) {
    if (x.is_zero()) return;
    Item& item = items_[i];
    item.k = x.k.clamp();
    item.top = x.top();
    item.sign = x.is_negative() ? ~limb(0) : 0;
    if (even_ && line_up(i, x)) {
        item.n = x.m.size();
    } else {
        even_ = false;
        item.n = x.m.size();
        limb* at;
        if (item.n <= width_) {
            at = &block_[i * width_];
        } else {
            long_.emplace_back(item.n);         // moving the outer vector doesn't move what is in these
            at = long_.back().data();
        }
        for (std::size_t j = 0; j < item.n; j++) at[j] = x.m[j];
        item.at = at;
    }
    empty_ = false;
}

namespace {

constexpr long long FAR = 100'000'000'000'000'000;     // exponents like this are TooFar
constexpr long long WIDEST = 30000;                    // and so are digits that are spread out this much
constexpr std::size_t FEW = 24;                        // up to so many limbs are multiplied one by one

// Signed 192-bit words, in two's complement.
struct Column {
    limb a = 0, b = 0, c = 0;

    void add(Wide t, limb sign) {               // the caller counts the ones that are missing for sign
        Total s{a, b, c};
        s.add({t.hi ^ sign, t.lo ^ sign});
        a = s.a;
        b = s.b;
        c = s.c + sign;
    }
    void add(const Column& t) {
        Total s{a, b, c};
        s.add({t.b, t.a});
        a = s.a;
        b = s.b;
        c = s.c + t.c;
    }
    void add_small(limb n) {
        Total s{a, b, c};
        s.add({0, n});
        a = s.a;
        b = s.b;
        c = s.c;
    }
    bool negative() const { return c >> 63; }
    Total magnitude() const {
        if (!negative()) return {a, b, c};
        limb x = ~a + 1, y = ~b + (x == 0), z = ~c + (x == 0 && y == 0);
        return {x, y, z};
    }
};

// A sum of limbs.
struct Pair {
    limb a = 0, b = 0;

    void add(limb x) {
#if defined(__SIZEOF_INT128__)
        unsigned __int128 s = ((unsigned __int128)b << 64 | a) + x;
        a = (limb)s;
        b = (limb)(s >> 64);
#else
        a += x;
        b += a < x;
#endif
    }
};

}  // namespace

class SumOfProducts {
public:
    struct Part {
        const Strip *x, *y;
        std::size_t xs, ys;
        bool negative;
    };

    // Looks at the sizes. False if the numbers are too far apart.
    bool look(const Real* first, const Part* parts, std::size_t many, std::size_t count) {
        if (first && !first->is_zero()) {
            first_ = first;
            low = first->k.clamp();
            high = low + (long long)first->m.size();
            top = first->top();
            whole = low >= 0;
        }
        for (std::size_t q = 0; q < many; q++) {
            const Part& part = parts[q];
            const Strip::Item *x = part.x->items_.data() + part.xs, *y = part.y->items_.data() + part.ys;
            long long top = LLONG_MIN, down = LLONG_MAX, up = LLONG_MIN, lowest = 0;
            for (std::size_t t = 0; t < count; t++) {
                if (!x[t].n || !y[t].n) continue;
                long long k = x[t].k + y[t].k;
                top = std::max(top, x[t].top + y[t].top);
                down = std::min(down, k);
                up = std::max(up, k + (long long)(x[t].n + y[t].n));
                lowest = std::min(lowest, std::min(x[t].k, y[t].k));
            }
            if (top == LLONG_MIN) continue;     // one of the two is always 0
            used_[q] = true;
            if (part.x->even_ && part.y->even_) {
                down = part.x->k_ + part.y->k_;
                up = std::max(up, down + (long long)(part.x->used_ + part.y->used_));
            }
            low = std::min(low, down);
            high = std::max(high, up);
            this->top = std::max(this->top, top);
            whole = whole && lowest >= 0;
        }
        if (top == LLONG_MIN) return true;
        if (top > FAR || top < -FAR) return false;
        if (high - low > WIDEST / LIMB_DIGITS) {
            long long bottom = first_ ? first_->bottom() : LLONG_MAX;
            for (std::size_t q = 0; q < many; q++)
                for (std::size_t t = 0; t < count; t++) {
                    const Strip::Item &x = parts[q].x->items_[parts[q].xs + t], &y = parts[q].y->items_[parts[q].ys + t];
                    if (x.n && y.n) bottom = std::min(bottom, bottom_of(x) + bottom_of(y));
                }
            if (top - bottom > WIDEST) return false;
        }
        return true;
    }

    Real work(const Part* parts, std::size_t many, std::size_t count, long long p, bool subtract) {
        if (top == LLONG_MIN) return Real();
        std::size_t size = (std::size_t)(high - low) + 2;
        Column few[40];
        std::vector<Column> more;
        Column* column = few;
        if (size > 40) {
            more.resize(size);
            column = more.data();
        }
        if (first_) {
            std::size_t at = (std::size_t)(first_->k.clamp() - low);
            limb sign = first_->is_negative() ? ~limb(0) : 0;
            for (std::size_t i = 0; i < first_->m.size(); i++) {
                column[at + i].add({0, first_->m[i]}, sign);
                column[at + i].add_small(sign & 1);
            }
        }
        for (std::size_t q = 0; q < many; q++) {
            const Part& part = parts[q];
            if (!used_[q]) continue;
            limb flip = part.negative != subtract ? ~limb(0) : 0;
            if (part.x->even_ && part.y->even_ && part.x->used_ <= FEW && part.y->used_ <= FEW)
                even(part, count, flip, column + (part.x->k_ + part.y->k_ - low));
            else
                uneven(part, count, flip, column);
        }
        return finish(column, size, p);
    }

private:
    const Real* first_ = nullptr;
    bool used_[2] = {false, false};             // for each part
    long long low = LLONG_MAX, high = LLONG_MIN, top = LLONG_MIN;    // low and high count limbs, top digits
    bool whole = true;

    static long long bottom_of(const Strip::Item& x) {
        long long zeros = 0;
        for (limb v = x.at[0]; v % 10 == 0; v /= 10) zeros++;
        return x.k * LIMB_DIGITS + zeros;
    }

    // All numbers of a strip are in line, so each pair of limbs can go through all products at once.
    static void even(const Part& part, std::size_t count, limb flip, Column* column) {
        const std::size_t xw = part.x->width_, yw = part.y->width_, xn = part.x->used_, yn = part.y->used_;
        const Strip::Item *xi = part.x->items_.data() + part.xs, *yi = part.y->items_.data() + part.ys;
        const limb *x = part.x->block_.data() + part.xs * xw, *y = part.y->block_.data() + part.ys * yw;
        constexpr std::size_t BLOCK = 256;      // so that all of it stays in the cache
        limb signs[BLOCK];
        for (std::size_t from = 0; from < count; from += BLOCK) {
            std::size_t n = std::min(BLOCK, count - from);
            limb negatives = 0;
            for (std::size_t t = 0; t < n; t++) {
                signs[t] = xi[from + t].sign ^ yi[from + t].sign ^ flip;
                negatives += signs[t] & 1;
            }
            for (std::size_t i = 0; i < xn; i++)
                for (std::size_t j = 0; j < yn; j++) {
                    Pair low, high;             // of the halves of the products
                    const limb *a = x + from * xw + i, *b = y + from * yw + j;
                    for (std::size_t t = 0; t < n; t++, a += xw, b += yw) {
                        Wide product = mul_wide(*a, *b);
                        low.add(product.lo ^ signs[t]);
                        high.add(product.hi ^ signs[t]);
                    }
                    low.add(negatives);
                    Column total;
                    total.a = low.a;
                    total.b = high.a + low.b;
                    total.c = high.b + (total.b < low.b) - negatives;
                    column[i + j].add(total);
                }
        }
    }

    void uneven(const Part& part, std::size_t count, limb flip, Column* column) const {
        std::vector<limb> product;
        for (std::size_t t = 0; t < count; t++) {
            const Strip::Item &x = part.x->items_[part.xs + t], &y = part.y->items_[part.ys + t];
            if (!x.n || !y.n) continue;
            limb sign = x.sign ^ y.sign ^ flip;
            Column* at = column + (x.k + y.k - low);
            if (std::min(x.n, y.n) > FEW) {
                product.resize(x.n + y.n);
                multiply(product.data(), x.at, x.n, y.at, y.n);
                for (std::size_t i = 0; i < x.n + y.n; i++) {
                    at[i].add({0, product[i]}, sign);
                    at[i].add_small(sign & 1);
                }
                continue;
            }
            for (std::size_t c = 0; c + 1 < x.n + y.n; c++) {
                std::size_t from = c < y.n ? 0 : c - y.n + 1, to = std::min(c + 1, x.n);
                Column total;
                for (std::size_t i = from; i < to; i++) total.add(mul_wide(x.at[i], y.at[c - i]), sign);
                total.add_small(sign & (limb)(to - from));
                at[c].add(total);
            }
        }
    }

    Real finish(const Column* column, std::size_t size, long long p) const {
        limb few[2][48];
        std::vector<limb> more;
        limb* side[2] = {few[0], few[1]};
        std::size_t n = size + 4;
        if (n > 48) {
            more.resize(2 * n);
            side[0] = more.data();
            side[1] = more.data() + n;
        }
        for (int s = 0; s < 2; s++) {           // what is above 0 and what is below
            Total carry;
            for (std::size_t i = 0; i < n; i++) {
                if (i < size && column[i].negative() == (s == 1)) {
                    Total t = column[i].magnitude();
                    carry.add({t.b, t.a});
                    carry.c += t.c;
                }
                side[s][i] = carry.pop();
            }
        }
        int order = compare_limbs(side[0], side[1], n);
        if (!order) return Real();
        limb *large = side[order < 0], *small = side[order > 0];
        sub_limbs(large, large, n, small, n);
        BigInt m = BigInt::from_limbs(large, n);
        if (order < 0) m = -std::move(m);
        Real sum(std::move(m), low);
        if (whole && top <= MAX_EXACT) return sum;
        long long digits = p - std::max(0ll, top - sum.top());
        if (digits > 0) return round(std::move(sum), digits);
        if (digits < 0) return Real();
        Real unit = Real::from_decimal(1, sum.top() + 1);         // the last digit is above all of these
        if (compare(multiply(sum.abs(), 2, EXACT), unit) <= 0) return Real();
        return order < 0 ? -std::move(unit) : unit;
    }
};

Complex dot(const Complex* first, const Strips& x, std::size_t xs, const Strips& y, std::size_t ys,
            std::size_t count, bool subtract, long long p) {
    SumOfProducts::Part re[2] = {{&x.re, &y.re, xs, ys, false}, {&x.im, &y.im, xs, ys, true}};
    SumOfProducts::Part im[2] = {{&x.re, &y.im, xs, ys, false}, {&x.im, &y.re, xs, ys, false}};
    SumOfProducts real, imaginary;
    bool good = real.look(first ? &first->re : nullptr, re, 2, count);
    good = imaginary.look(first ? &first->im : nullptr, im, 2, count) && good;
    if (!good) throw TooFar();
    return {real.work(re, 2, count, p, subtract), imaginary.work(im, 2, count, p, subtract)};
}

}  // namespace ash
