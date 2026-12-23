#include "groups.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

#include "parallel.hpp"

namespace ash {
namespace {

bool has(const Bits& s, std::size_t i) { return s[i / 64] >> (i % 64) & 1; }
void put(Bits& s, std::size_t i) { s[i / 64] |= std::uint64_t(1) << (i % 64); }

struct Subgroup {
    Bits bits;
    Places members, generators;
};

class Lattice {
public:
    Lattice(std::size_t n, const std::vector<Places>& columns,
            const std::vector<std::pair<std::uint32_t, std::uint32_t>>& reached)
        : n_(n), table_(n * n) {
        // table_[y * n + x] = x * y
        for (std::size_t x = 0; x < n; x++) table_[x] = (std::uint16_t)x;
        for (std::size_t y = 1; y < n; y++) {
            const std::uint16_t* before = &table_[reached[y].first * n];
            const Places& step = columns[reached[y].second];
            for (std::size_t x = 0; x < n; x++) table_[y * n + x] = (std::uint16_t)step[before[x]];
        }
    }

    std::size_t product(std::size_t x, std::size_t y) const { return table_[y * n_ + x]; }

    // The subgroup made by H and g (J. Dimino's method: add the cosets H * x).
    Subgroup join(const Subgroup& H, std::uint32_t g) const {
        Subgroup r = H;
        r.generators.push_back(g);
        Places pending{g};
        while (!pending.empty()) {
            std::uint32_t x = pending.back();
            pending.pop_back();
            if (has(r.bits, x)) continue;
            for (std::uint32_t h : H.members) {
                std::uint32_t y = (std::uint32_t)product(h, x);
                put(r.bits, y);
                r.members.push_back(y);
            }
            for (std::uint32_t s : r.generators) pending.push_back((std::uint32_t)product(x, s));
        }
        return r;
    }

    Subgroup trivial() const {
        Subgroup r{Bits(n_ / 64 + 1), {0}, {}};
        put(r.bits, 0);
        return r;
    }

private:
    std::size_t n_;
    std::vector<std::uint16_t> table_;
};

bool is_prime_power(std::size_t n) {
    std::size_t p = 2;
    while (p * p <= n && n % p) p++;
    if (n % p) return n > 1;
    while (n % p == 0) n /= p;
    return n == 1;
}

}  // namespace

std::vector<Bits> subgroup_classes(std::size_t n, const std::vector<Places>& columns,
                                   const std::vector<std::pair<std::uint32_t, std::uint32_t>>& reached,
                                   const std::vector<Places>& conjugations) {
    if (n > 65535) throw std::length_error("this group is too large");
    const Lattice G(n, columns, reached);
    const Subgroup one = G.trivial();

    // Every subgroup is made by cyclic ones of prime power order, so add these one by one.
    std::set<Bits> cyclic;
    Places firsts;
    for (std::uint32_t x = 1; x < n; x++) {
        std::size_t order = 1;
        for (std::size_t y = x; y; y = G.product(y, x)) order++;
        if (is_prime_power(order) && cyclic.insert(G.join(one, x).bits).second)
            firsts.push_back(x);
    }

    std::set<Bits> seen;
    std::vector<Subgroup> found;
    auto add = [&](Subgroup&& H) {
        if (!seen.insert(H.bits).second) return;
        std::vector<Places> same{H.members};
        while (!same.empty()) {
            check_interrupt();
            Places members = std::move(same.back());
            same.pop_back();
            for (const Places& c : conjugations) {
                Bits bits(n / 64 + 1);
                for (std::uint32_t x : members) put(bits, c[x]);
                if (seen.insert(std::move(bits)).second) {
                    Places moved;
                    for (std::uint32_t x : members) moved.push_back(c[x]);
                    same.push_back(std::move(moved));
                }
            }
        }
        found.push_back(std::move(H));
    };
    add(G.trivial());
    for (std::size_t i = 0; i < found.size(); i++) {
        const Subgroup H = found[i];
        if (H.members.size() == n) continue;
        Bits tried(n / 64 + 1);     // one element from each coset H * x is enough
        for (std::uint32_t x : firsts) {
            check_interrupt();
            if (has(H.bits, x) || has(tried, x)) continue;
            for (std::uint32_t h : H.members) put(tried, G.product(h, x));
            add(G.join(H, x));
        }
    }
    std::vector<Bits> out;
    for (Subgroup& H : found) out.push_back(std::move(H.bits));
    return out;
}

namespace {

class Cosets {
public:
    static constexpr std::uint32_t NONE = 0xffffffff;

    Cosets(std::size_t letters, std::size_t most) : letters_(letters), most_(most) { fresh(); }

    void trace(std::uint32_t c, const Places& word) {
        std::size_t i = 0, j = word.size();       // what is left is word[i] ... word[j - 1]
        std::uint32_t f = c, b = c;
        while (true) {
            while (i < j && at(f, word[i]) != NONE) f = at(f, word[i++]);
            while (i < j && at(b, word[j - 1] ^ 1) != NONE) b = at(b, word[--j] ^ 1);
            if (i == j) {
                if (f != b) merge(f, b);
                return;
            }
            if (i + 1 == j) {                     // one gap: it is known now
                at(f, word[i]) = b;
                at(b, word[i] ^ 1) = f;
                return;
            }
            define(f, word[i]);
        }
    }

    std::vector<Places> run(const std::vector<Places>& relations, const std::vector<Places>& subgroup) {
        for (const Places& w : subgroup) trace(0, w);
        for (std::uint32_t c = 0; c < parent_.size(); c++) {
            if (c % 1024 == 0) check_interrupt();
            for (const Places& w : relations) {
                if (parent_[c] != c) break;
                trace(c, w);
            }
            if (parent_[c] != c) continue;
            for (std::uint32_t x = 0; x < letters_; x++)
                if (at(c, x) == NONE) define(c, x);
        }
        // Number the ones that are left in the order they are first met.
        Places number(parent_.size(), NONE), order{0};
        number[0] = 0;
        for (std::size_t i = 0; i < order.size(); i++)
            for (std::uint32_t x = 0; x < letters_; x++) {
                std::uint32_t d = at(order[i], x);
                if (number[d] == NONE) {
                    number[d] = (std::uint32_t)order.size();
                    order.push_back(d);
                }
            }
        std::vector<Places> out(letters_);
        for (std::uint32_t x = 0; x < letters_; x++)
            for (std::uint32_t c : order) out[x].push_back(number[at(c, x)]);
        return out;
    }

private:
    std::uint32_t& at(std::uint32_t c, std::uint32_t x) { return table_[c * letters_ + x]; }

    std::uint32_t fresh() {
        parent_.push_back((std::uint32_t)parent_.size());
        table_.resize(table_.size() + letters_, NONE);
        alive_++;
        return parent_.back();
    }

    void define(std::uint32_t c, std::uint32_t x) {
        if (alive_ >= most_ || parent_.size() >= 8 * most_)
            throw std::invalid_argument("this needs more than " + std::to_string(most_) +
                                        " cosets: the group may be infinite, or try a bigger most=");
        std::uint32_t d = fresh();
        at(c, x) = d;
        at(d, x ^ 1) = c;
    }

    std::uint32_t top(std::uint32_t c) {
        while (parent_[c] != c) c = parent_[c] = parent_[parent_[c]];
        return c;
    }

    void merge(std::uint32_t a, std::uint32_t b) {   // a and b turned out to be the same
        std::vector<std::pair<std::uint32_t, std::uint32_t>> pending{{a, b}};
        while (!pending.empty()) {
            a = top(pending.back().first);
            b = top(pending.back().second);
            pending.pop_back();
            if (a == b) continue;
            if (a > b) std::swap(a, b);
            parent_[b] = a;
            alive_--;
            for (std::uint32_t x = 0; x < letters_; x++) {
                std::uint32_t c = at(b, x);
                if (c == NONE) continue;
                at(b, x) = NONE;
                if (at(c, x ^ 1) == b) at(c, x ^ 1) = NONE;
                std::uint32_t a2 = top(a), c2 = top(c);
                if (at(a2, x) != NONE) {
                    pending.push_back({at(a2, x), c2});
                } else if (at(c2, x ^ 1) != NONE) {
                    pending.push_back({at(c2, x ^ 1), a2});
                } else {
                    at(a2, x) = c2;
                    at(c2, x ^ 1) = a2;
                }
            }
        }
    }

    std::size_t letters_, most_, alive_ = 0;
    std::vector<std::uint32_t> table_, parent_;
};

}  // namespace

std::vector<Places> coset_table(std::size_t letters, const std::vector<Places>& relations,
                                const std::vector<Places>& subgroup, std::size_t most) {
    if (most > 100000000) throw std::invalid_argument("most can be at most 100000000");
    return Cosets(letters, most).run(relations, subgroup);
}

}  // namespace ash
