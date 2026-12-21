// ============================================================================
// include/sw/kpu/program/csp/lang/lex.hpp
// The CSP language's lexer and its syntax error: names (which may hold single dots, "bm.egress"), integers, decimals,
// shapes ("32x32"), symbols ("->", "..", "+->"), and '//' comments. csp 2's reader (distributed_text.hpp) is built on
// it; it came out of the flat parser (parse.hpp) when the flat format retired (the one-format migration, M6-2).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sw::kpu::program::csp::lang {

class SyntaxError : public std::runtime_error {
public:
    SyntaxError(int line, const std::string& what)
        : std::runtime_error("csp line " + std::to_string(line) + ": " + what), line_(line) {}
    int line() const { return line_; }
private:
    int line_;
};

// ---- lexer ------------------------------------------------------------------------------------

struct Token {
    enum class Kind : std::uint8_t { Ident, Int, Num, Sym, End } kind = Kind::End;
    std::string text;
    int line = 0;
};

inline std::vector<Token> lex(const std::string& src) {
    std::vector<Token> out;
    int line = 1;
    std::size_t i = 0;
    auto push = [&](Token::Kind k, std::string t) { out.push_back({k, std::move(t), line}); };
    while (i < src.size()) {
        const char c = src[i];
        if (c == '\n') { ++line; ++i; continue; }
        if (std::isspace(static_cast<unsigned char>(c))) { ++i; continue; }
        if (c == '/' && i + 1 < src.size() && src[i + 1] == '/') {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            std::size_t j = i;
            while (j < src.size() && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
            // A decimal ("1.0", "0.5", "1e-07", "9.99999975e-05"), but not a range ("0..8").
            bool real = false;
            if (j + 1 < src.size() && src[j] == '.' && std::isdigit(static_cast<unsigned char>(src[j + 1]))) {
                ++j;
                while (j < src.size() && std::isdigit(static_cast<unsigned char>(src[j]))) ++j;
                real = true;
            }
            if (j < src.size() && (src[j] == 'e' || src[j] == 'E')) {
                std::size_t k = j + 1;
                if (k < src.size() && (src[k] == '+' || src[k] == '-')) ++k;
                if (k < src.size() && std::isdigit(static_cast<unsigned char>(src[k]))) {
                    while (k < src.size() && std::isdigit(static_cast<unsigned char>(src[k]))) ++k;
                    j = k;
                    real = true;
                }
            }
            if (real) {
                push(Token::Kind::Num, src.substr(i, j - i));
                i = j;
                continue;
            }
            push(Token::Kind::Int, src.substr(i, j - i));
            i = j;
            // A shape "32x32": the 'x' is a separator, not the start of a name.
            if (i + 1 < src.size() && src[i] == 'x' && std::isdigit(static_cast<unsigned char>(src[i + 1]))) {
                push(Token::Kind::Sym, "x");
                ++i;
            }
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            std::size_t j = i;
            // A name may hold single dots ("bm.egress"); ".." starts a range ("i..k").
            while (j < src.size() && (std::isalnum(static_cast<unsigned char>(src[j])) || src[j] == '_' ||
                                      (src[j] == '.' && !(j + 1 < src.size() && src[j + 1] == '.'))))
                ++j;
            while (j > i && src[j - 1] == '.') --j;
            push(Token::Kind::Ident, src.substr(i, j - i));
            i = j;
            continue;
        }
        for (const char* s : {"+->", "->", ".."}) {
            const std::string sym = s;
            if (src.compare(i, sym.size(), sym) == 0) {
                push(Token::Kind::Sym, sym);
                i += sym.size();
                goto next;
            }
        }
        // '.' alone: an L1 station's side after its node, l1[0].a:5 (#962); in a name or a number it is theirs.
        if (std::string("{}()[],;:=@+-*.").find(c) != std::string::npos) {
            push(Token::Kind::Sym, std::string(1, c));
            ++i;
            continue;
        }
        throw SyntaxError(line, std::string("unexpected character '") + c + "'");
    next:;
    }
    push(Token::Kind::End, "end of file");
    return out;
}

}  // namespace sw::kpu::program::csp::lang
