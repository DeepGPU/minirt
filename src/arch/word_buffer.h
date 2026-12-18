#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mini_runtime {
namespace arch {

class WordBuffer {
public:
    static constexpr size_t kCapacity = 4096;

    WordBuffer() {}

    void push_back(uint32_t word) {
        if (size_ < kCapacity) {
            words_[size_++] = word;
        } else {
            overflowed_ = true;
        }
    }

    void append(const uint32_t* words, size_t count) {
        if (count > kCapacity - size_) {
            overflowed_ = true;
            return;
        }
        std::memcpy(words_ + size_, words, count * sizeof(uint32_t));
        size_ += count;
    }

    void clear() {
        size_ = 0;
        overflowed_ = false;
    }

    const uint32_t* data() const { return words_; }
    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    bool overflowed() const { return overflowed_; }
    uint32_t operator[](size_t index) const { return words_[index]; }
    const uint32_t* begin() const { return words_; }
    const uint32_t* end() const { return words_ + size_; }

private:
    size_t size_ = 0;
    bool overflowed_ = false;
    uint32_t words_[kCapacity];
};

inline bool operator==(const WordBuffer& words, const std::vector<uint32_t>& expected) {
    return words.size() == expected.size() &&
           std::memcmp(words.data(), expected.data(), words.size() * sizeof(uint32_t)) == 0;
}

}
}
