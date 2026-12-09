// ============================================================================
// include/sw/kpu/program/serialize/tileops_format.hpp
// The tile-op trace, as a file (#265 increment 1).
//
// ADR 0001 D1 makes the tile-op TileProgram the portable program, so this is the
// format that has to survive: a program written today must still load and
// execute identically later, or the "portable" claim is decoration.
//
// TEXT, LINE-ORIENTED, one record per line, deliberately (design note §5). tile-op trace
// files are op lists, not weights, so being greppable, diffable and reviewable in
// a pull request is worth more than parse speed for a format whose consumer then
// runs a simulation orders of magnitude longer. A golden corpus whose rot shows up
// in a diff is a corpus that cannot rot quietly -- which is exactly how
// kernels/bin/*.kpubin died: opcodes renumbered with no version bump, and those
// files now abort with "std::get: wrong index for variant". A crash is not a
// diagnostic.
//
// Op fields are KEYED rather than positional (kind=..., in=..., out=...), which
// is what makes the add-only rule of §4/R5 cheap: a new optional attribute is a
// new key that old readers ignore, and no existing field moves.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#pragma once

#include <sw/kpu/program/tile_program.hpp>
#include <sw/kpu/version.hpp>

#include <cctype>
#include <cmath>
#include <cstdint>
#include <istream>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sw::kpu::program::serialize {

// ----------------------------------------------------------------------------
// Versions (design note §4, requirements R1/R3/R4)
//
// Three axes, because they answer different questions and move at different
// rates: the CONTAINER's structure, the OP SET's semantics, and who produced the
// file. Adding an op is not the same kind of change as adding a record.
// ----------------------------------------------------------------------------
struct Version {
    unsigned major = 0, minor = 0, patch = 0;

    std::string str() const {
        return std::to_string(major) + "." + std::to_string(minor) + "." +
               std::to_string(patch);
    }
    // Ordering is on (major, minor, patch), so a reader can compare its own
    // support against a file's demand without string games.
    bool operator<(const Version& o) const {
        if (major != o.major) return major < o.major;
        if (minor != o.minor) return minor < o.minor;
        return patch < o.patch;
    }
    bool operator==(const Version& o) const {
        return major == o.major && minor == o.minor && patch == o.patch;
    }
    bool operator<=(const Version& o) const { return *this < o || *this == o; }
};

// The magic: a tile-op trace's first word (#837). KPUTILEOPS, spelled out: never shortened to KPUTOPS, which reads as
// TOPS. Files written before #837 open with KPUL0, from when the trace was called the L0 trace; the reader takes them
// until v0.12.0 and says so (LoadInfo::legacy_magic), then refuses them like any other wrong magic.
//
// NO VERSION MOVES WITH THE MAGIC. The container version says which records a file uses (format_for), and the rename
// adds none and changes no record's meaning. A reader from before #837 refuses a KPUTILEOPS file by its magic
// (NotATileOpsTrace), so the rename cannot be mis-read silently, which is what a version bump would guard against.
inline constexpr const char* kMagic = "KPUTILEOPS";
inline constexpr const char* kLegacyMagic = "KPUL0";   // accepted until v0.12.0 (#837)

// The dataflow names this build can reconstruct, which are the SpaceTimeMap presets' own
// names rather than the CLI's aliases -- the file records what the map calls itself, so a
// write/read pair cannot disagree about spelling.
inline const std::vector<std::string>& known_dataflows() {
    static const std::vector<std::string> v = {
        "output-stationary", "weight(B)-stationary", "A-stationary", "fully-streaming(hex)",
    };
    return v;
}

inline bool is_known_dataflow(const std::string& name) {
    for (const std::string& k : known_dataflows()) if (k == name) return true;
    return false;
}

// What this build writes, and what it can read.
//
// 1.1.0 added the VALUES_ROW record; 1.2.0 adds STREAMS. The op set has not changed for
// either, which is why the two axes are separate: a new container record is not a new
// operator. (Opset 1.2.0 and container 1.2.0 share a number by coincidence.)
inline Version format_version()  { return {1, 4, 0}; }   // container structure: 1.3.0 adds
                                                         // OPERAND type= (an operand's number
                                                         // system, numeric.hpp; #394); 1.4.0
                                                         // OPERAND acc= (its accumulator's; #427)
inline Version opset_version()   { return {1, 10, 0}; }   // the TileOpKind surface this build
                                                         // implements: 1.1.0 adds BIAS_ADD and
                                                         // ACTIVATION (act=); 1.2.0 adds the L3
                                                         // transactions (L3_*, l3= slot= bank=);
                                                         // 1.3.0 the L2 ones (L2_*, l2= slot=);
                                                         // 1.4.0 ACC_INIT (an accumulator's
                                                         // initial value); 1.5.0 MATMUL_MERGE
                                                         // (the Combiner's merge of a partial,
                                                         // merge= l2= slot=; #429); 1.6.0
                                                         // BLOCK_CONVERT (format=; #427);
                                                         // 1.7.0 REQUANT (m= shift=; #427);
                                                         // 1.8.0 BIAS_ADD and ACTIVATION on a
                                                         // requantized operand: a bias in its
                                                         // accumulator type, relu on its own
                                                         // (no new field; #427); 1.9.0
                                                         // REQUANT_CHANNELS (in= the m and s
                                                         // vectors: a per-channel scale; #427);
                                                         // 1.10.0 MERGE_INIT (an L2
                                                         // accumulator's init, added on its
                                                         // first merge; #427)

// The op set a FILE needs, written on its OPSET line: what is in it, not who wrote it -- the
// rule min_consumer_for() states. A matmul or LU program uses only 1.0.0 ops, so its bytes do
// not change with a build that knows more (the checked-in corpus stays byte-identical), and a
// 1.0.0 reader can tell from the line that it can run it.
//
// MIN_CONSUMER does not depend on the op set: a reader older than an op refuses the op by name
// (parse_kind, R8), and no op added since 1.0.0 put a new field on an existing op, which an
// older reader would drop silently. Keep it that way, or make MIN_CONSUMER see the op set.
inline Version opset_for(const TileProgram& prog) {
    Version v{1, 0, 0};
    for (const TileOp& op : prog.ops()) if (op.kind == TileOpKind::MergeInit) return Version{1, 10, 0};
    for (const TileOp& op : prog.ops()) if (op.kind == TileOpKind::RequantChannels) return Version{1, 9, 0};
    // 1.8.0 adds no field: a 1.7.0 reader parses the ops, and its kernels refuse them on integer
    // operands (fp32 only) rather than compute them wrongly, so MIN_CONSUMER need not move.
    for (const TileOp& op : prog.ops())
        if ((op.kind == TileOpKind::BiasAdd || op.kind == TileOpKind::Activation) && !op.outputs.empty() &&
            prog.has_operand(op.outputs.front().operand) &&
            prog.operand(op.outputs.front().operand).acc_type() != prog.operand(op.outputs.front().operand).type)
            return Version{1, 8, 0};
    for (const TileOp& op : prog.ops()) if (op.kind == TileOpKind::Requant) return Version{1, 7, 0};
    for (const TileOp& op : prog.ops()) if (op.kind == TileOpKind::BlockConvert) return Version{1, 6, 0};
    for (const TileOp& op : prog.ops()) if (op.kind == TileOpKind::MatMulMerge) return Version{1, 5, 0};
    for (const TileOp& op : prog.ops()) if (op.kind == TileOpKind::AccInit) return Version{1, 4, 0};
    for (const TileOp& op : prog.ops()) if (is_l2(op.kind)) return Version{1, 3, 0};
    for (const TileOp& op : prog.ops()) {
        if (is_l3(op.kind)) return Version{1, 2, 0};
        if (op.kind == TileOpKind::BiasAdd || op.kind == TileOpKind::Activation) v = Version{1, 1, 0};
    }
    return v;
}
inline Version reader_version()  { return {1, 4, 0}; }   // what THIS reader supports

// Does any operand carry a number system other than fp32 (OPERAND type=)?
inline bool has_typed_operands(const TileProgram& prog) {
    for (const std::string& k : prog.operand_order())
        if (!prog.operand(k).fp32()) return true;
    return false;
}
// The container version a FILE needs, by the same rule as opset_for: what is in it. A program
// whose operands are all fp32 writes 1.2.0, so the checked-in corpus stays byte-identical.
// Does any operand compute in a number system other than its own (OPERAND acc=)?
inline bool has_acc_operands(const TileProgram& prog) {
    for (const std::string& k : prog.operand_order())
        if (!prog.operand(k).acc.empty()) return true;
    return false;
}
inline Version format_for(const TileProgram& prog) {
    if (has_acc_operands(prog)) return Version{1, 4, 0};
    return has_typed_operands(prog) ? Version{1, 3, 0} : Version{1, 2, 0};
}

// The oldest reader that can be trusted with this file, which depends on WHAT IS IN IT
// rather than on who wrote it. This is the whole mechanism of R4, and getting it wrong is
// silent: a 1.0.0 reader does not know VALUES_ROW, so it would SKIP every value record,
// accept the file, and execute a test case with zero-initialised inputs -- a confident
// wrong answer rather than a refusal.
//
// A kernel stays readable by 1.0.0 because nothing was added to it. The asymmetry is the
// point: a blanket bump would needlessly orphan files that are still perfectly readable.
//
// THE RULE for future changes: a new record that carries SEMANTICS must raise
// min_consumer for files that use it; a new optional ATTRIBUTE need not, because ignoring
// it is harmless by construction (R8).
// Applying the rule this header already states: a STREAMS record carries SEMANTICS, so a
// file using it must demand a reader that understands it. A 1.1.0 reader would skip STREAMS
// and execute with no L1 timing at all -- the same class of silent wrong answer that
// VALUES_ROW would have produced on a 1.0.0 reader.
// OPERAND type= carries SEMANTICS by the same rule: a 1.2.0 reader would ignore the attribute
// and read an int8 operand's values as fp32 -- so a file with a typed operand demands 1.3.0.
// OPERAND acc= by the same rule: a 1.3.0 reader would ignore it and read an accumulator's words
// in the operand's type -- so a file with one demands 1.4.0.
inline Version min_consumer_for(bool has_values, bool has_streams = false, bool has_types = false,
                                bool has_acc = false) {
    if (has_acc) return Version{1, 4, 0};
    if (has_types) return Version{1, 3, 0};
    if (has_streams) return Version{1, 2, 0};
    return has_values ? Version{1, 1, 0} : Version{1, 0, 0};
}

// R1c: who produced the file, at ITS OWN version. Reusing the format version here
// would make the field useless for the thing it exists for -- identifying a
// producer that wrote bad files (R4's bad_producers list needs a version that
// tracks the build, not one that tracks the schema).
inline Version producer_version() {
    return {static_cast<unsigned>(sw::kpu::VERSION_MAJOR),
            static_cast<unsigned>(sw::kpu::VERSION_MINOR),
            static_cast<unsigned>(sw::kpu::VERSION_PATCH)};
}

// ----------------------------------------------------------------------------
// One error type, so a caller can distinguish "this file is not for me" from
// "this file is broken" without parsing a message.
// ----------------------------------------------------------------------------
class FormatError : public std::runtime_error {
public:
    enum class Cause {
        NotATileOpsTrace,        // missing or wrong magic
        MalformedPreamble,  // a required preamble record missing or unparseable
        UnsupportedVersion, // the file demands a newer reader (R4)
        UnknownOp,          // an op this build does not implement (R8: refuse)
        MalformedRecord,    // a record missing a required field
        Truncated,          // ended before END
    };
    FormatError(Cause c, const std::string& what)
        : std::runtime_error(what), cause_(c) {}
    Cause cause() const { return cause_; }
private:
    Cause cause_;
};

// ----------------------------------------------------------------------------
// Writing
// ----------------------------------------------------------------------------
namespace detail {

// Quote a record field. CONTROL CHARACTERS MUST BE ENCODED, not merely escaped: the
// reader is getline()-based, so a literal newline inside a value splits one record into
// two, and a value containing a line reading END would terminate the read early and
// silently drop every op after it. Escaping only " and \ left that reachable.
inline std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    out += '"';
    return out;
}

// Reserved characters in the OPERAND component of a coordinate, percent-encoded. A
// TensorOperand name is a free string, and coord() used to write it raw -- so a name
// containing a space, ':' or ';' produced a file write_tileops() could emit and read_tileops()
// could not parse. Encoding is narrow on purpose: only what the coordinate grammar and
// the field splitter treat as structure.
inline std::string encode_operand(const std::string& s) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        const bool reserved = c == '%' || c == ':' || c == ';' || c == ',' || c == '"' ||
                              c == '\\' || c <= ' ' || c == 0x7f;
        if (reserved) {
            out += '%';
            out += hex[(c >> 4) & 0xF];
            out += hex[c & 0xF];
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

inline std::string coord(const TileCoord& c) {
    return encode_operand(c.operand) + ":" + std::to_string(c.ti) + "," +
           std::to_string(c.tj);
}

// Enough digits to round-trip a float exactly, and independent of the caller's locale.
//
// MEASURED, not assumed: decimal at max_digits10 round-trips every finite value tried
// (1.0000001f, -0.0f, denormal min, FLT_MIN, FLT_MAX, pi, 1e-7). std::hexfloat -- the
// canonical advice for exact float text -- does NOT: libstdc++'s operator>> will not parse
// a hex float even with the manipulator set, so it reads back inexactly. See
// docs/plans/l0-program-serialization.md §5.
//
// NON-FINITE VALUES GET EXPLICIT TOKENS, because operator>> parses none of inf/-inf/nan in
// either encoding. They are not hypothetical: a masked attention value is -inf.
inline std::string exact_float(float f) {
    if (std::isnan(f)) return "nan";
    if (std::isinf(f)) return f < 0.0f ? "-inf" : "inf";
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(std::numeric_limits<float>::max_digits10) << f;
    return os.str();
}

inline float parse_float(const std::string& s, const std::string& where) {
    if (s == "nan")  return std::numeric_limits<float>::quiet_NaN();
    if (s == "inf")  return std::numeric_limits<float>::infinity();
    if (s == "-inf") return -std::numeric_limits<float>::infinity();
    // Read as double, then narrow. libc++'s operator>> into a float fails on a denormal
    // (strtof reports ERANGE, and the stream turns that into failbit), so denorm_min did not
    // read back on macOS; as a double it is an ordinary value. Narrowing is exact for what
    // exact_float writes: 9 significant digits put the text within ~5e-9 (relative) of its
    // float, far from any rounding midpoint, so the double step cannot double-round.
    // std::from_chars(float) would avoid the detour, but needs macOS 26 at runtime.
    std::istringstream is(s);
    is.imbue(std::locale::classic());       // never the caller's decimal separator
    double d = 0.0;
    is >> d;
    if (!is || !is.eof())
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": '" + s + "' is not a number");
    // RANGE IS CHECKED BEFORE THE CAST: narrowing a finite double outside float's range is
    // undefined behaviour, so testing the result for inf afterwards would be too late. The
    // bound is FLT_MAX plus half an ulp, the first value that rounds to inf, rather than
    // FLT_MAX itself -- FLT_MAX's own 9-digit text is slightly above FLT_MAX as a double,
    // yet rounds back to it.
    constexpr double kFirstOverflow = 0x1.ffffffp+127;
    if (std::fabs(d) >= kFirstOverflow)
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": '" + s + "' is outside the range of a float");
    const float v = static_cast<float>(d);
    // Underflow to zero would silently change the value; a denormal is kept exactly.
    if (v == 0.0f && d != 0.0)
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": '" + s + "' is too small for a float, and "
                          "would read back as zero");
    return v;
}

inline std::string coord_list(const std::vector<TileCoord>& v) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) out += ";";
        out += coord(v[i]);
    }
    return out;
}

} // namespace detail

// What to include. Values are optional BY DESIGN, not by omission: a program with
// values is a TEST CASE, one without is a KERNEL, and the file says which so a reader
// never has to infer it from zeros (design note §3).
struct WriteOptions {
    bool include_values = false;
    // The L1 stream annotation, as the DATAFLOW CHOICE rather than its consequences.
    // Empty means none (ADR §7.4: annotations are optional at the transactional level).
    std::string dataflow;
};

inline void write_tileops(std::ostream& os, const TileProgram& prog, const WriteOptions& opt = {}) {
    os << kMagic << " " << format_for(prog).str() << "\n";
    os << "MIN_CONSUMER "
       << min_consumer_for(opt.include_values, !opt.dataflow.empty(), has_typed_operands(prog), has_acc_operands(prog)).str()
       << "\n";
    os << "OPSET tile " << opset_for(prog).str() << "\n";
    os << "PRODUCER kpu-sim " << producer_version().str() << "\n";
    os << "PROGRAM " << detail::quote(prog.name()) << "\n";
    os << "VALUES " << (opt.include_values ? "inline" : "none") << "\n";
    // THE CHOICE, NOT THE DERIVED ANNOTATIONS. A StreamProgram's signatures, network,
    // wavefront timings and array extents are all functions of the space-time map and the
    // program, so writing them would be storing a cache of a pure function -- and a cache
    // can contradict its input. A file that records the choice cannot be internally
    // inconsistent, and the consumer re-derives.
    //
    // The cost is stated rather than hidden: a hand-tuned StreamProgram that is NOT
    // reproducible from a named map cannot be represented by this version. Nothing in the
    // repo produces one -- every StreamProgram comes from derive_matmul_streams(prog, map)
    // -- and the reader refuses an unknown dataflow name rather than guessing.
    //
    // VALIDATED HERE, not only on the way back in. read_tileops refuses an unknown dataflow, so
    // a writer that accepted one would emit a file ITS OWN READER REJECTS -- and the caller
    // would discover it on some other machine, from a file that is already the artifact.
    // Aliases are deliberately NOT normalized: this layer knows the canonical names in
    // known_dataflows() and nothing about anyone's command line, so accepting "ws" here
    // would put alias knowledge in the format. The caller converts.
    if (!opt.dataflow.empty()) {
        if (!is_known_dataflow(opt.dataflow)) {
            std::string known;
            for (const std::string& k : known_dataflows())
                known += (known.empty() ? "" : ", ") + k;
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: STREAMS: refusing to write unknown dataflow '" +
                              opt.dataflow + "': the readable names are " + known);
        }
        os << "STREAMS dataflow=" << detail::quote(opt.dataflow) << "\n";
    }

    for (const std::string& key : prog.operand_order()) {
        const TensorOperand& op = prog.operand(key);
        // Logical shape AND tile shape, because ragged trailing tiles are derived
        // from both and a file that dropped either would not round-trip.
        os << "OPERAND " << detail::quote(op.name) << " rows=" << op.rows
           << " cols=" << op.cols << " tile_rows=" << op.tile_rows
           << " tile_cols=" << op.tile_cols;
        if (!op.fp32()) os << " type=" << op.type;     // fp32 is unwritten (format 1.3.0)
        if (!op.acc.empty()) os << " acc=" << op.acc;   // format 1.4.0
        os << "\n";
    }

    // One record PER ROW, so a changed row is one changed line in a diff -- the property
    // that makes a checked-in corpus reviewable, which is why the format is text at all.
    // A whole operand on one line would make any change look like a total rewrite.
    if (opt.include_values) {
        for (const std::string& key : prog.operand_order()) {
            const TensorOperand& tensor = prog.operand(key);
            for (Dim r = 0; r < tensor.rows; ++r) {
                os << "VALUES_ROW " << detail::quote(tensor.name) << " " << r;
                for (Dim c = 0; c < tensor.cols; ++c) {
                    if (tensor.fp32()) os << " " << detail::exact_float(tensor.at(r, c));
                    else os << " " << std::to_string(static_cast<long long>(tensor.value(r, c)));   // exact; no locale grouping
                }
                os << "\n";
            }
        }
    }

    for (const TileOp& op : prog.ops()) {
        os << "OP kind=" << to_string(op.kind);
        if (!op.inputs.empty())  os << " in=" << detail::coord_list(op.inputs);
        if (!op.outputs.empty()) os << " out=" << detail::coord_list(op.outputs);
        if (op.kind == TileOpKind::Feed || op.kind == TileOpKind::Drain) {
            os << " port_kind=" << (op.port_kind == PortKind::Input ? "input" : "output");
            if (!op.port.empty()) os << " port=" << detail::quote(op.port);
        }
        // alpha is written only when it is not the default, so a diff of two programs
        // shows what actually differs rather than what is merely present.
        //
        // WRITTEN WITH max_digits10 THROUGH A CLASSIC-LOCALE STREAM. The default 6
        // significant digits do not round-trip a float: 1.0000001f writes as "1" and
        // reads back as 1.0f, and the reloaded program then computes a DIFFERENT
        // RESULT -- which breaks the bit-identical claim this whole format rests on. The
        // existing tests only used alpha=-1, which is exact, so they could not see it.
        // The classic locale matters for the same reason: an imbued locale can write
        // "-0,5", which the reader then rejects.
        if ((op.kind == TileOpKind::MatMulAccum || op.kind == TileOpKind::MatMulMerge) && op.alpha != 1.0f)
            os << " alpha=" << detail::exact_float(op.alpha);
        if (op.kind == TileOpKind::MatMulMerge)
            os << " merge=" << (op.overwrite ? "overwrite" : "accumulate") << " l2=" << op.l2.cf << " slot=" << op.l2.slot;
        if (op.pivot_slot >= 0) os << " pivot=" << op.pivot_slot;
        if (op.kind == TileOpKind::Activation) os << " act=" << to_string(op.act);
        if (op.kind == TileOpKind::BlockConvert) os << " format=" << op.format;
        if (op.kind == TileOpKind::Requant) os << " m=" << op.scale_m << " shift=" << op.scale_shift;
        if (is_l3(op.kind)) os << " l3=" << op.l3.l3_tile << " slot=" << op.l3.slot << " bank=" << op.l3.bank;
        if (is_l2(op.kind)) os << " l2=" << op.l2.cf << " slot=" << op.l2.slot;
        if (!op.label.empty()) os << " label=" << detail::quote(op.label);
        os << "\n";
    }
    os << "END\n";
}

// ----------------------------------------------------------------------------
// Reading
// ----------------------------------------------------------------------------
namespace detail {

inline std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

inline Version parse_version(const std::string& s, const std::string& where) {
    Version v;
    char dot1 = 0, dot2 = 0;
    std::istringstream is(s);
    if (!(is >> v.major) || !(is >> dot1) || dot1 != '.' || !(is >> v.minor) ||
        !(is >> dot2) || dot2 != '.' || !(is >> v.patch))
        throw FormatError(FormatError::Cause::MalformedPreamble,
                          "tileops: " + where + ": '" + s + "' is not MAJOR.MINOR.PATCH");
    return v;
}

// Split a record into its leading keyword and its keyed fields. Quoted values may
// contain spaces, which is why this is not a plain istringstream loop.
inline std::string split_fields(const std::string& line,
                                std::map<std::string, std::string>& fields) {
    std::size_t i = 0;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    const std::size_t kw_begin = i;
    while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    const std::string keyword = line.substr(kw_begin, i - kw_begin);

    while (i < line.size()) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i >= line.size()) break;
        const std::size_t key_begin = i;
        while (i < line.size() && line[i] != '=' &&
               !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        const std::string key = line.substr(key_begin, i - key_begin);
        std::string value;
        if (i < line.size() && line[i] == '=') {
            ++i;
            if (i < line.size() && line[i] == '"') {
                ++i;
                while (i < line.size() && line[i] != '"') {
                    // Decode symmetrically with quote(). Stripping the backslash and
                    // keeping the next character would turn \n into a literal 'n'.
                    if (line[i] == '\\' && i + 1 < line.size()) {
                        switch (line[i + 1]) {
                            case 'n': value += '\n'; break;
                            case 'r': value += '\r'; break;
                            case 't': value += '\t'; break;
                            default:  value += line[i + 1]; break;   // " and backslash
                        }
                        i += 2;
                        continue;
                    }
                    value += line[i++];
                }
                if (i < line.size()) ++i;         // closing quote
            } else {
                const std::size_t v_begin = i;
                while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i])))
                    ++i;
                value = line.substr(v_begin, i - v_begin);
            }
        }
        if (!key.empty()) fields[key] = value;
    }
    return keyword;
}

inline const std::string& require(const std::map<std::string, std::string>& f,
                                  const std::string& key, const std::string& where) {
    const auto it = f.find(key);
    if (it == f.end())
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": missing required field '" + key + "'");
    return it->second;
}

// BOUNDED, because std::stoul alone is not enough for a file format. It accepts a sign
// and leading whitespace, so "-1" becomes ULONG_MAX, the cast to Dim becomes UINT32_MAX,
// and TensorOperand then tries to allocate rows*cols floats -- an oversized allocation or
// a length_error thrown from OUTSIDE this function, so a caller catching FormatError would
// not catch it. A value above Dim's range would also be silently truncated by the cast.
//
// This is the second time today that a bare std::stoul has been the bug (the driver CLI
// was the first), because I wrote a fresh parser instead of reusing a checked one.
inline unsigned long long to_bounded(const std::string& s, unsigned long long max_value,
                                     const std::string& where) {
    if (s.empty() || !std::isdigit(static_cast<unsigned char>(s[0])))
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": '" + s +
                          "' is not a non-negative integer (no sign, no leading space)");
    try {
        std::size_t used = 0;
        const unsigned long long v = std::stoull(s, &used);
        if (used != s.size())
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: " + where + ": '" + s + "' has trailing characters");
        if (v > max_value)
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: " + where + ": " + s + " exceeds the maximum " +
                              std::to_string(max_value) + " this field can hold");
        return v;
    } catch (const FormatError&) {
        throw;
    } catch (const std::exception&) {
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": '" + s + "' is not representable");
    }
}

inline Dim to_dim(const std::string& s, const std::string& where) {
    return static_cast<Dim>(
        to_bounded(s, static_cast<unsigned long long>(std::numeric_limits<Dim>::max()), where));
}

// Percent-decode the operand component, symmetrically with encode_operand().
inline std::string decode_operand(const std::string& s, const std::string& where) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '%') { out += s[i]; continue; }
        if (i + 2 >= s.size())
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: " + where + ": truncated percent escape in '" + s + "'");
        const auto nib = [&](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: " + where + ": bad percent escape in '" + s + "'");
        };
        out += static_cast<char>((nib(s[i + 1]) << 4) | nib(s[i + 2]));
        i += 2;
    }
    return out;
}

inline TileCoord parse_coord(const std::string& s, const std::string& where) {
    const auto colon = s.find(':');
    const auto comma = s.find(',', colon == std::string::npos ? 0 : colon);
    if (colon == std::string::npos || comma == std::string::npos)
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: " + where + ": '" + s + "' is not operand:ti,tj");
    TileCoord c;
    c.operand = decode_operand(s.substr(0, colon), where);
    c.ti = to_dim(s.substr(colon + 1, comma - colon - 1), where);
    c.tj = to_dim(s.substr(comma + 1), where);
    return c;
}

inline std::vector<TileCoord> parse_coords(const std::string& s, const std::string& where) {
    std::vector<TileCoord> out;
    std::size_t begin = 0;
    while (begin <= s.size()) {
        const auto sep = s.find(';', begin);
        const std::string tok = s.substr(begin, sep == std::string::npos ? std::string::npos
                                                                        : sep - begin);
        if (!tok.empty()) out.push_back(parse_coord(tok, where));
        if (sep == std::string::npos) break;
        begin = sep + 1;
    }
    return out;
}

// R8: an unknown OP is refused. Executing a program containing an op this build
// does not implement would compute the wrong answer silently, which is strictly
// worse than failing to load.
inline TileOpKind parse_kind(const std::string& s) {
    for (TileOpKind k : {TileOpKind::Feed, TileOpKind::Drain, TileOpKind::MatMulAccum,
                         TileOpKind::LuDiagFactor, TileOpKind::PivotApply,
                         TileOpKind::TrsmLowerLeft, TileOpKind::TrsmUpperRight,
                         TileOpKind::BiasAdd, TileOpKind::Activation, TileOpKind::L3Load,
                         TileOpKind::L3Store, TileOpKind::L3Move, TileOpKind::L3Writeback,
                         TileOpKind::L3Release, TileOpKind::L3Inherit, TileOpKind::L3Retain,
                         TileOpKind::L2Stage, TileOpKind::L2Release, TileOpKind::AccInit,
                         TileOpKind::MatMulMerge, TileOpKind::BlockConvert, TileOpKind::Requant,
                         TileOpKind::RequantChannels, TileOpKind::MergeInit})
        if (s == to_string(k)) return k;
    throw FormatError(FormatError::Cause::UnknownOp,
                      "tileops: unknown op '" + s + "': this build implements opset tile " +
                      opset_version().str() + ", so it cannot execute this program");
}

} // namespace detail

// What the reader found, so a caller never infers "kernel or test case" from zeros.
struct LoadInfo {
    bool has_values = false;     // the file declared VALUES inline and carried them
    // The file opened with the pre-#837 magic, KPUL0: read as before, and the caller should say it is deprecated.
    bool legacy_magic = false;
    // The L1 stream annotation, if any. The CALLER re-derives the StreamProgram from this
    // plus the program; the file stores the choice, not its consequences.
    bool has_streams = false;
    std::string dataflow;
};

// Read a program. Throws FormatError, never a variant or bad_alloc surprise.
inline TileProgram read_tileops(std::istream& is, LoadInfo* info = nullptr) {
    std::string line;
    // ---- preamble -----------------------------------------------------------
    // THE MAGIC IS THE FIRST LINE, with nothing before it -- not even a comment. A file
    // has to be identifiable by its opening bytes, which is the whole job of a magic, and
    // anything permitted in front of it defeats that. Comments are allowed on every line
    // AFTER it.
    if (!std::getline(is, line))
        throw FormatError(FormatError::Cause::Truncated, "tileops: empty input");
    bool legacy_magic = false;
    {
        std::istringstream first(detail::trim(line));
        std::string magic, ver;
        first >> magic >> ver;
        if (magic != kMagic && magic != kLegacyMagic)
            throw FormatError(FormatError::Cause::NotATileOpsTrace,
                              "tileops: expected magic '" + std::string(kMagic) + "' (or the deprecated '" +
                              std::string(kLegacyMagic) + "'), got '" + magic + "'");
        legacy_magic = magic == kLegacyMagic;
        const Version file_format = detail::parse_version(ver, "format version");
        // A MAJOR bump means the container changed shape, so an older reader must
        // not try. Minor/patch are additive by the R5 rule.
        if (reader_version().major < file_format.major)
            throw FormatError(FormatError::Cause::UnsupportedVersion,
                              "tileops: file format " + file_format.str() +
                              " is newer than this reader (" + reader_version().str() + ")");
    }

    std::string name, declared_dataflow;
    bool declares_values = false, saw_min_consumer = false, saw_end = false;
    // RETAINED, not merely checked against this reader. What a file DEMANDS and what its
    // contents NEED are two different things, and only the second is derivable here.
    Version declared_min{0, 0, 0};
    // A preamble field appears at most once. Without this a second record silently wins:
    // two STREAMS records with different dataflows leave the file holding two conflicting
    // choices while LoadInfo reports one, which is the same shape as every other
    // self-contradiction this reader refuses.
    std::set<std::string> seen_preamble;
    TileProgram prog;
    std::vector<TileOp> ops;
    std::vector<TensorOperand> operands;
    // Rows are collected as they arrive and applied after the registry exists, because a
    // VALUES_ROW can legally precede or follow its OPERAND and neither order should be
    // privileged by the parser.
    // The values as written: an operand's number system decides how they read, and its OPERAND
    // record may follow its rows.
    struct PendingRow { std::string operand; Dim row; std::vector<std::string> values; };
    std::vector<PendingRow> rows;

    while (std::getline(is, line)) {
        const std::string rec = detail::trim(line);
        if (rec.empty() || rec[0] == '#') continue;

        std::map<std::string, std::string> f;
        const std::string kw = detail::split_fields(rec, f);

        if (kw == "MIN_CONSUMER" || kw == "PROGRAM" || kw == "VALUES" || kw == "STREAMS" ||
            kw == "OPSET" || kw == "PRODUCER") {
            if (!seen_preamble.insert(kw).second)
                throw FormatError(FormatError::Cause::MalformedPreamble,
                                  "tileops: " + kw + " appears more than once: a second record "
                                  "would silently replace the first");
        }

        if (kw == "MIN_CONSUMER") {
            // R4, the requirement with teeth: the FILE says which reader it needs,
            // and an older one refuses cleanly instead of mis-parsing.
            std::istringstream v(rec.substr(kw.size()));
            std::string s;
            v >> s;
            const Version need = detail::parse_version(s, "MIN_CONSUMER");
            if (!(need <= reader_version()))
                throw FormatError(FormatError::Cause::UnsupportedVersion,
                                  "tileops: file requires a reader >= " + need.str() +
                                  "; this build is " + reader_version().str());
            declared_min = need;
            saw_min_consumer = true;
        } else if (kw == "PROGRAM") {
            // The name is one quoted positional token. Routed through the same keyed
            // parser so quoting and escaping behave identically everywhere -- a program
            // named `a"b` must round-trip like any other string.
            std::map<std::string, std::string> kv;
            detail::split_fields("PROGRAM name=" + detail::trim(rec.substr(kw.size())), kv);
            name = kv.count("name") ? kv["name"] : "";
        } else if (kw == "VALUES") {
            const std::string rest = detail::trim(rec.substr(kw.size()));
            if (rest != "inline" && rest != "none")
                throw FormatError(FormatError::Cause::MalformedPreamble,
                                  "tileops: VALUES: expected 'inline' or 'none', got '" + rest +
                                  "'");
            declares_values = (rest == "inline");
        } else if (kw == "STREAMS") {
            // An unknown dataflow is REFUSED, not ignored: this build could not reconstruct
            // the annotation, so it would execute with different L1 timing than the file
            // describes while reporting success. That is the same silent-wrong-answer shape
            // the version gate exists to prevent, one level down.
            const auto it = f.find("dataflow");
            if (it == f.end() || it->second.empty())
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: STREAMS: missing dataflow");
            if (!is_known_dataflow(it->second)) {
                std::string known;
                for (const std::string& k : known_dataflows())
                    known += (known.empty() ? "" : ", ") + k;
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: STREAMS: unknown dataflow '" + it->second +
                                  "': this build can reconstruct " + known);
            }
            declared_dataflow = it->second;
        } else if (kw == "VALUES_ROW") {
            // "VALUES_ROW <quoted operand> <row> v0 v1 ..." -- positional after the name,
            // because a row is a list and keying each element would be noise.
            const std::string rest = detail::trim(rec.substr(kw.size()));
            std::map<std::string, std::string> kv;
            detail::split_fields("VALUES_ROW name=" + rest, kv);
            PendingRow pr;
            pr.operand = kv.count("name") ? kv["name"] : "";
            if (pr.operand.empty())
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: VALUES_ROW: missing operand name");
            // Skip past the quoted name to reach the positional numbers.
            std::size_t p = rest.find('"');
            if (p != std::string::npos) {
                ++p;
                while (p < rest.size() && rest[p] != '"') {
                    if (rest[p] == '\\' && p + 1 < rest.size()) ++p;
                    ++p;
                }
                if (p < rest.size()) ++p;
            } else {
                p = rest.find(' ');
            }
            std::istringstream nums(p == std::string::npos ? std::string()
                                                          : rest.substr(p));
            std::string tok;
            if (!(nums >> tok))
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: VALUES_ROW \"" + pr.operand + "\": missing row index");
            pr.row = detail::to_dim(tok, "VALUES_ROW row");
            while (nums >> tok)
                pr.values.push_back(tok);
            rows.push_back(std::move(pr));
        } else if (kw == "OPERAND") {
            // The name is the first positional token, quoted; the rest are keyed.
            const std::string rest = detail::trim(rec.substr(kw.size()));
            std::map<std::string, std::string> kv;
            detail::split_fields("OPERAND name=" + rest, kv);
            const std::string op_name = kv.count("name") ? kv["name"] : "";
            if (op_name.empty())
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: OPERAND: missing name");
            operands.emplace_back(op_name,
                                  detail::to_dim(detail::require(kv, "rows", "OPERAND"), "OPERAND"),
                                  detail::to_dim(detail::require(kv, "cols", "OPERAND"), "OPERAND"),
                                  detail::to_dim(detail::require(kv, "tile_rows", "OPERAND"), "OPERAND"),
                                  detail::to_dim(detail::require(kv, "tile_cols", "OPERAND"), "OPERAND"));
            if (kv.count("type")) {
                const numeric::NumberSystem* ns = numeric::find(kv["type"]);
                if (!ns || (ns->kind != numeric::Kind::Integer && ns->name != numeric::kFp32))
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OPERAND \"" + op_name + "\": type '" + kv["type"] +
                                      "' is not a number system this build reads (" + numeric::names() + ")");
                operands.back().type = kv["type"];
            }
            if (kv.count("acc")) {
                const numeric::NumberSystem* ns = numeric::find(kv["acc"]);
                if (!ns || ns->kind != numeric::Kind::Integer)
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OPERAND \"" + op_name + "\": acc '" + kv["acc"] +
                                      "' is not an integer number system this build reads (" + numeric::names() + ")");
                operands.back().acc = kv["acc"];
            }
        } else if (kw == "OP") {
            TileOp op;
            op.kind = detail::parse_kind(detail::require(f, "kind", "OP"));
            if (f.count("in"))  op.inputs = detail::parse_coords(f["in"], "OP in");
            if (f.count("out")) op.outputs = detail::parse_coords(f["out"], "OP out");
            if (f.count("port_kind"))
                op.port_kind = (f["port_kind"] == "output") ? PortKind::Output
                                                            : PortKind::Input;
            if (f.count("port")) op.port = f["port"];
            if (f.count("alpha")) op.alpha = detail::parse_float(f["alpha"], "OP alpha");
            if (f.count("pivot"))
                op.pivot_slot = static_cast<int>(detail::to_bounded(
                    f["pivot"],
                    static_cast<unsigned long long>(std::numeric_limits<int>::max()),
                    "OP pivot"));
            if (op.kind == TileOpKind::Activation) {
                // Required, not optional: an activation without its function has no meaning.
                const std::string act = detail::require(f, "act", "OP");
                if (!parse_activation(act, op.act))
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OP ACTIVATION act=" + act + ": relu, gelu, silu or atan");
            }
            if (is_l3(op.kind)) {
                // Required: an L3 transaction is its address. One tile, written out=.
                const auto u32 = [&](const char* key) {
                    return static_cast<std::uint32_t>(detail::to_bounded(
                        detail::require(f, key, "OP"),
                        static_cast<unsigned long long>(std::numeric_limits<std::uint32_t>::max()),
                        std::string("OP ") + key));
                };
                op.l3.l3_tile = u32("l3");
                op.l3.slot = u32("slot");
                op.l3.bank = u32("bank");
                if (op.outputs.size() != 1 || !op.inputs.empty())
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      std::string("tileops: OP ") + to_string(op.kind) + ": an L3 transaction names one "
                                      "tile, as out=");
            }
            if (is_l2(op.kind)) {
                // Required: an L2 transaction is its address. One tile, written out=.
                const auto u32 = [&](const char* key) {
                    return static_cast<std::uint32_t>(detail::to_bounded(
                        detail::require(f, key, "OP"),
                        static_cast<unsigned long long>(std::numeric_limits<std::uint32_t>::max()),
                        std::string("OP ") + key));
                };
                op.l2.cf = u32("l2");
                op.l2.slot = u32("slot");
                if (op.outputs.size() != 1 || !op.inputs.empty())
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      std::string("tileops: OP ") + to_string(op.kind) + ": an L2 transaction names one "
                                      "tile, as out=");
            }
            if (op.kind == TileOpKind::Requant) {
                // Required: a requantization is its multiplier and shift, on one tile, written out=.
                // Whole fields only: a converted prefix (m=3.5, shift=9x) is refused, not truncated.
                try {
                    const std::string ms = detail::require(f, "m", "OP"), ss = detail::require(f, "shift", "OP");
                    std::size_t mu = 0, su = 0;
                    op.scale_m = std::stoll(ms, &mu);
                    op.scale_shift = std::stoi(ss, &su);
                    if (mu != ms.size() || su != ss.size()) throw std::invalid_argument("trailing characters");
                } catch (const std::logic_error&) {
                    throw FormatError(FormatError::Cause::MalformedRecord, "tileops: OP REQUANT: m= and shift= are integers");
                }
                if (op.outputs.size() != 1 || !op.inputs.empty())
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OP REQUANT: out= names the one tile it requantizes");
            }
            if (op.kind == TileOpKind::MergeInit && (op.outputs.size() != 1 || op.inputs.size() != 1))
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: OP MERGE_INIT: in= names the init's tile, out= the accumulator's");
            if (op.kind == TileOpKind::RequantChannels && (op.outputs.size() != 1 || op.inputs.size() != 2))
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: OP REQUANT_CHANNELS: in= names the multipliers' and the shifts' vector tiles, "
                                  "out= the one tile it requantizes");
            if (op.kind == TileOpKind::BlockConvert) {
                // Required: a conversion is its format, on one tile, written out=.
                op.format = detail::require(f, "format", "OP");
                if (!numeric::is_block_format(op.format))
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OP BLOCK_CONVERT format=" + op.format + ": " + numeric::block_format_names());
                if (op.outputs.size() != 1 || !op.inputs.empty())
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OP BLOCK_CONVERT: out= names the one tile it converts");
            }
            if (op.kind == TileOpKind::MatMulMerge) {
                // Required: a merge is its mode and the partial's L2 slot.
                const std::string m = detail::require(f, "merge", "OP");
                if (m != "overwrite" && m != "accumulate")
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OP MATMUL_MERGE merge=" + m + ": overwrite or accumulate");
                op.overwrite = m == "overwrite";
                const auto u32 = [&](const char* key) {
                    return static_cast<std::uint32_t>(detail::to_bounded(
                        detail::require(f, key, "OP"),
                        static_cast<unsigned long long>(std::numeric_limits<std::uint32_t>::max()),
                        std::string("OP ") + key));
                };
                op.l2.cf = u32("l2");
                op.l2.slot = u32("slot");
                if (op.outputs.size() != 1 || op.inputs.size() != 2)
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: OP MATMUL_MERGE: in= names A and B, out= the result tile");
            }
            if (f.count("label")) op.label = f["label"];
            // R8, the other half: an unknown OPTIONAL FIELD is ignored, so a minor
            // producer bump stays readable instead of failing on a key that carries
            // no semantics this build needs.
            ops.push_back(std::move(op));
        } else if (kw == "END") {
            saw_end = true;
            break;
        }
        // OPSET / PRODUCER and any future preamble record: recorded by the writer,
        // not required by this reader beyond the gates above.
    }

    if (!saw_min_consumer)
        throw FormatError(FormatError::Cause::MalformedPreamble,
                          "tileops: missing MIN_CONSUMER; refusing rather than guessing which "
                          "reader this file was written for");
    if (!saw_end)
        throw FormatError(FormatError::Cause::Truncated,
                          "tileops: input ended before END: the file is truncated, and a "
                          "partial program would execute a partial answer");

    // ---- validate against the program's own registry ------------------------
    // Without this, a malformed file does not fail here -- it fails LATER, in a worse
    // place. A duplicate OPERAND throws std::invalid_argument from add_operand(), which a
    // caller catching FormatError does not catch. An op naming an undeclared operand
    // throws only at execution. And a ti/tj beyond the operand's tile grid INDEXES
    // TensorOperand::values PAST ITS END -- undefined behaviour, not a diagnostic, from a
    // file a loader accepted.
    TileProgram out(name);
    for (TensorOperand& o : operands) {
        if (out.has_operand(o.name))
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: OPERAND \"" + o.name + "\" declared twice");
        try {
            out.add_operand(std::move(o));
        } catch (const std::exception& e) {
            // Includes an allocation the file asks for but the process cannot provide:
            // that is a property of the file, so it is reported as one.
            throw FormatError(FormatError::Cause::MalformedRecord,
                              std::string("tileops: OPERAND rejected: ") + e.what());
        }
    }

    auto check_coord = [&out](const TileCoord& c, const std::string& where) {
        if (!out.has_operand(c.operand))
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: " + where + ": tile " + c.to_string() +
                              " names operand \"" + c.operand +
                              "\", which the file never declares");
        const TensorOperand& op = out.operand(c.operand);
        if (c.ti >= op.n_tile_rows() || c.tj >= op.n_tile_cols())
            throw FormatError(FormatError::Cause::MalformedRecord,
                              "tileops: " + where + ": tile " + c.to_string() +
                              " is outside operand \"" + c.operand + "\"'s " +
                              std::to_string(op.n_tile_rows()) + "x" +
                              std::to_string(op.n_tile_cols()) + " tile grid");
    };
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const std::string where = "OP " + std::to_string(i) + " (" +
                                  std::string(to_string(ops[i].kind)) + ")";
        for (const TileCoord& c : ops[i].inputs)  check_coord(c, where + " in");
        for (const TileCoord& c : ops[i].outputs) check_coord(c, where + " out");
    }

    for (TileOp& o : ops) out.push(std::move(o));

    // ---- values ------------------------------------------------------------
    // Strict, deliberately. A test case that silently lost some of its inputs is worse
    // than one that refuses to load: it would run, and produce an answer nobody could
    // tell was wrong.
    if (!rows.empty() && !declares_values)
        throw FormatError(FormatError::Cause::MalformedRecord,
                          "tileops: VALUES_ROW records present but the preamble says "
                          "'VALUES none': the file contradicts itself about whether it "
                          "carries inputs");

    if (declares_values) {
        std::map<std::string, std::vector<bool>> filled;
        for (const std::string& key : out.operand_order())
            filled[key].assign(out.operand(key).rows, false);

        for (const PendingRow& pr : rows) {
            if (!out.has_operand(pr.operand))
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: VALUES_ROW \"" + pr.operand +
                                  "\": no such operand is declared");
            TensorOperand& tensor = out.operand(pr.operand);
            if (pr.row >= tensor.rows)
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: VALUES_ROW \"" + pr.operand + "\" row " +
                                  std::to_string(pr.row) + " is outside its " +
                                  std::to_string(tensor.rows) + " rows");
            if (pr.values.size() != tensor.cols)
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: VALUES_ROW \"" + pr.operand + "\" row " +
                                  std::to_string(pr.row) + " has " +
                                  std::to_string(pr.values.size()) + " values, expected " +
                                  std::to_string(tensor.cols));
            if (filled[pr.operand][pr.row])
                throw FormatError(FormatError::Cause::MalformedRecord,
                                  "tileops: VALUES_ROW \"" + pr.operand + "\" row " +
                                  std::to_string(pr.row) + " appears twice");
            if (tensor.fp32()) {
                for (Dim c = 0; c < tensor.cols; ++c)
                    tensor.at(pr.row, c) = detail::parse_float(pr.values[c], "VALUES_ROW value");
            } else {
                // An integer number system: each value an integer within the type's range.
                const numeric::NumberSystem& ns = numeric::get(tensor.type);
                const long long hi = (1LL << (ns.bits - 1)) - 1, lo = -(1LL << (ns.bits - 1));
                for (Dim c = 0; c < tensor.cols; ++c) {
                    const std::string& tok = pr.values[c];
                    std::size_t used = 0;
                    long long v = 0;
                    try { v = std::stoll(tok, &used); } catch (const std::exception&) { used = 0; }
                    if (used != tok.size() || tok.empty() || v < lo || v > hi)
                        throw FormatError(FormatError::Cause::MalformedRecord,
                                          "tileops: VALUES_ROW \"" + pr.operand + "\" row " + std::to_string(pr.row) +
                                          ": '" + tok + "' is not a " + tensor.type + " value");
                    tensor.set_value(pr.row, c, static_cast<double>(v));
                }
            }
            filled[pr.operand][pr.row] = true;
        }

        for (const auto& [key, seen] : filled)
            for (std::size_t r = 0; r < seen.size(); ++r)
                if (!seen[r])
                    throw FormatError(FormatError::Cause::MalformedRecord,
                                      "tileops: VALUES inline, but operand \"" + key +
                                      "\" is missing row " + std::to_string(r) +
                                      ": a partially valued program would compute a "
                                      "partial answer");
    }

    // THE DECLARATION MUST COVER THE CONTENT. A file carrying STREAMS while declaring
    // MIN_CONSUMER 1.1.0 loads here and is ALSO accepted by a 1.1.0 reader, which skips the
    // record and runs with no L1 timing at all -- reporting success for a run the file does
    // not describe. The same argument applies to VALUES inline under 1.0.0, so the rule is
    // the general one: what the content needs, the preamble must demand.
    //
    // One-directional on purpose: a file may demand MORE than its content needs (a
    // conservative producer, or a fixture built to exercise the gate), and that costs
    // nothing but readers.
    {
        const Version needed =
            min_consumer_for(declares_values, !declared_dataflow.empty(), has_typed_operands(out), has_acc_operands(out));
        if (!(needed <= declared_min))
            throw FormatError(FormatError::Cause::MalformedPreamble,
                              "tileops: the file declares MIN_CONSUMER " + declared_min.str() +
                              " but its records need " + needed.str() +
                              ": a reader at the declared version would skip them and run "
                              "something the file does not describe");
    }

    if (info) {
        info->has_values = declares_values;
        info->legacy_magic = legacy_magic;
        info->has_streams = !declared_dataflow.empty();
        info->dataflow = declared_dataflow;
    }
    return out;
}

// Convenience round-trip helpers, so callers do not each reinvent the streams.
inline std::string to_string(const TileProgram& prog, const WriteOptions& opt = {}) {
    std::ostringstream os;
    write_tileops(os, prog, opt);
    return os.str();
}

inline TileProgram from_string(const std::string& text, LoadInfo* info = nullptr) {
    std::istringstream is(text);
    return read_tileops(is, info);
}

// A test case carries its inputs; a kernel does not. Both are wanted, so the caller says
// which it is writing rather than the writer guessing from the contents.
inline std::string to_test_case(const TileProgram& prog) {
    WriteOptions opt;
    opt.include_values = true;
    return to_string(prog, opt);
}

inline std::string to_test_case(const TileProgram& prog, const std::string& dataflow) {
    WriteOptions opt;
    opt.include_values = true;
    opt.dataflow = dataflow;
    return to_string(prog, opt);
}

} // namespace sw::kpu::program::serialize
