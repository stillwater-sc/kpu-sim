// ============================================================================
// tools/kpu-run/kpu_run.cpp
// kpu-run — execute a Domain Flow Program and compare the simulation models.
//
// Increment 1 of #285. The point is DIFFERENTIAL TESTING, not convenience:
// values are level-invariant (ADR 0002 §2), so a disagreement between two levels
// is a bug signal by construction. A level that returns plausible TIMING while
// computing wrong VALUES is the failure mode this simulator is most exposed to,
// because timing is what everyone looks at.
//
// Exit codes: 0 agreement, 1 value disagreement, 2 usage/refusal.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2024-2025 Stillwater Supercomputing, Inc.
// ============================================================================
#include <sw/kpu/program/driver/execution_level.hpp>
#include <sw/kpu/program/driver/program_spec.hpp>
#include <sw/kpu/program/platform/deployment_json.hpp>
#include <sw/kpu/program/tile_check.hpp>
#include <sw/kpu/program/platform/virtual_platform.hpp>
#include <sw/kpu/program/driver/step_cursor.hpp>
#include <sw/kpu/program/serialize/tileops_format.hpp>
#include <sw/kpu/program/record/tile_flow_record.hpp>
#include <sw/kpu/program/csp/distributed_behavioral.hpp>
#include <sw/kpu/program/csp/distributed_tileops.hpp>
#include <sw/kpu/program/csp/distributed_transactional.hpp>
#include <sw/kpu/program/csp/distributed_resource.hpp>
#include <sw/kpu/program/csp/distributed_step.hpp>
#include <sw/kpu/program/tile_program_reference.hpp>
#include <sw/kpu/cycle/system/machine_run.hpp>
#include <sw/kpu/cycle/system/schedule_rates.hpp>
#include <sw/kpu/program/csp/lang/distributed_text.hpp>
#include <sw/kpu/cycle/record/mflow_recorder.hpp>
#include <sw/kpu/cycle/trace.hpp>
#include <sw/kpu/program/record/memory_flow_record.hpp>
#include <sw/kpu/version.hpp>
#include <sw/trace/trace_exporter.hpp>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <algorithm>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace sw::kpu::program;
using namespace sw::kpu::program::driver;

namespace {

void usage() {
    std::cout <<
R"(kpu-run — the simulator: execute a program at one or more levels and compare them.
kpu-run runs a program; it does not write one. kpu-csp-gen writes CSP programs.

  --program <file.csp>      execute a CSP PROGRAM in csp 2, the one program format (write one
                            with kpu-csp-gen --distributed; tests/program/csp2 holds the programs
                            the one-format migration carried): L-B, L-T1, L-T2 and the mesh machine (L-CA),
                            on a dmm_mesh --deploy, such as tests/program/deploy/kpu_dmm_1x1.json,
                            with --run-dir and --bin-ps (below). A program the
                            mesh machine does not model yet (an fp32 gemm, #794) runs at L-B, L-T1
                            and L-T2, checked by its tile-op trace's replay, and says why L-CA did not run.
                            A flat (csp 1.x) program is refused: the flat format retired (M5-3b).
                            The flat machine's own options retired with its path (M3d-2b-2); each
                            is refused with where its job went
  --deploy <file.json>      the machine, as a deployment spec (ADR 0002 §3.5): a dmm_mesh
                            deployment, one per run
  --inputs <values.tileops> a CSP program's inputs, from a tile-op trace's values (default:
                            synthesized from its operands)
  --emit-tileops <file.tileops>
                            write the program's TILE-OP TRACE (L-B's, in the order it ran the actions),
                            inputs inline, once every level that ran has agreed and the trace's
                            replay reproduced L-B: a test case, and how the golden corpus is
                            made (kpu-sim is the one source of a tile-op trace)
  --emit-tileops-kernel <file.tileops>
                            the trace, structure only (VALUES none)
  --emit-tileops-result <file.tileops>
                            the agreed values: the corpus's expected-output half
  --level <level>           a csp 2 program: the one timed level to run, beside L-B, the oracle:
                            behavioral (L-B), block-sequential (L-T1), resource-transactional (L-T2)
                            or cycle-accurate (L-CA). Default all: every level. A tile-op trace runs
                            at L-B only
  --run-dir <dir>           write the run's records into one directory, under fixed names (below)
  --aflow <spec>            with --run-dir, record the PE-array dataflow (#836) into aflow/: each
                            L2 row's read, return, parallel write into its L1 stream buffer and its
                            element stream, and every PE register each clock. <spec> is "on" (node 0,
                            the whole run, a 256 MB cap) or comma-separated keys: node=<n> (repeat
                            it for more nodes), from=<clock>, to=<clock> (the clocks [from, to)),
                            cap=<MB>. A record that reaches its cap stops there, and says so
                            (docs/02-simulation/aflow-format.md)

  --program <file.dcsp>     the same, by its older name: a csp 2 program (processes on a DMM mesh's
                            nodes) on the deployment's DMM machine at L-CA, with L-B as the oracle: the inputs loaded, every
                            tile the machine leaves in L3, L2 and DRAM checked against L-B's.
                            Needs --deploy (a dmm_mesh deployment); takes --run-dir, which writes
                            the records the debug server's views read: run.json, which names the
                            ones this run wrote and, for a run that failed, why; summary.txt;
                            trace.tileops (L-B's tile-op trace, inputs inline) when its replay reproduced L-B;
                            tflow/ (L-T1's tile-flow record, .tflow 7) when L-T1 can
                            time the program; and when the mesh machine runs it, structure.json
                            (the block tree and floorplan), xue/ (the XUE series and state runs),
                            dflow/ (.dflow 7: the program's steps and the machine's transactions),
                            lb.dflow/ (L-B's record: its steps and every tile's values) when the
                            record can carry its types, counters.json (every component's and
                            link's counters, the laws' input) and each DMA engine's memory-flow
                            record (mem.mflow/, mem.dma<e>.mflow/) when its recorder can record it. A file is a program bound to a mesh
                            when its text starts with "csp 2" (the one bound format), or its name
                            ends in .dcsp
  --bin-ps <ps>             a dcsp run's XUE bin, in picoseconds: xue/'s finest time step, and
                            its size, which grows as the run's length over it (default 1000, 1 ns)
  --step                    after the run, walk a csp 2 program a step at a time: at L-B an action a
                            step, executed (the default), or with --level resource-transactional at
                            L-T2 a resource transaction a step, each action's values taking effect
                            once it finishes. L-T1 and L-CA do not step yet
  --step-limit <n>          the steps --step shows (default 40; 0: every step)
  --program <file.tileops>  execute a tile-op trace FROM A FILE (#265). A tile-op trace is the
                            oracle CSP runs answer to: it runs at L-B only. With it:
                            --fill-inputs (synthesize the inputs of a file that carries
                            none), --deploy, --emit-tileops (the program before it runs),
                            --emit-tileops-result, --step, --step-limit
  -h, --help

Values are checked against L-B, the oracle (the other levels refine the behavioral model),
over EVERY operand rather than just the result: a level that scribbled on an input is a model
bug too. Each tile is read as float32 and every element must lie within |a - o| <= 1e-6 +
1e-4|o| of L-B's: a data path may reorder a reduction, so bit equality is not the bar
(retire-l0-derivations §3.8). A tile out of bound exits 1. L-B also writes the program's
tile-op trace, and that trace's replay must reproduce L-B bit for bit before it is written.
)";
}

void print_run(const RunOutcome& o) {
    std::cout << "  " << std::left << std::setw(24) << to_string(o.level)
              << std::setw(6) << short_name(o.level);
    if (!o.has_timing) std::cout << "timing: not modelled at this level";
    else std::cout << "makespan " << std::right << std::setw(8) << o.makespan;
    std::cout << "   " << o.ops << " ops\n";
}

// ---- a CSP program (docs/plans/kpu-run-csp-programs.md step 2) ------------------------------
//
// The program is the input. Its tile-op trace is its oracle: the trace's ops, run by TileProgramReference on
// the same inputs, when the program is small enough to trace.
bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// --run-dir's run.json (docs/plans/cycle-mflow-and-debug-server.md §3.6): what ran, on what, how it
// ended, and where its artifacts are. Written as "running" before the run and replaced when it ends,
// each time through a temporary file and a rename, so a reader (the debug server) never sees half
// of one.
struct RunManifest {
    std::string dir;
    nlohmann::json j;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    RunManifest(std::string d, const std::vector<std::string>& args, const std::string& device,
                const std::string& kind = "memory-subsystem")
        : dir(std::move(d)) {
        std::vector<std::string> command{"kpu-run"};
        command.insert(command.end(), args.begin(), args.end());
        const std::time_t now = std::time(nullptr);
        std::tm utc{};
#ifdef _WIN32
        gmtime_s(&utc, &now);
#else
        gmtime_r(&now, &utc);
#endif
        char started[32];
        std::strftime(started, sizeof started, "%Y-%m-%dT%H:%M:%SZ", &utc);
        j = {{"format", "kpu-run"}, {"version", 1}, {"kind", kind}, {"command", command},
             {"build", std::string(sw::kpu::VERSION_FULL)}, {"git", std::string(sw::kpu::GIT_COMMIT)},
             {"device", device}, {"started", started},
             {"status", "running"}, {"artifacts", nlohmann::json::object()}};
    }
    // Write it: false (with the reason on stderr) if the file could not be written.
    bool write() const {
        const std::string path = dir + "/run.json", tmp = path + ".tmp";
        {
            // Closed and checked before the rename: a write that fails only as the stream flushes
            // must not publish a short run.json, and leaves the previous one in place.
            std::ofstream out(tmp);
            out << j.dump(1) << "\n";
            out.close();
            if (!out) {
                std::cerr << "kpu-run: cannot write " << tmp << "\n";
                std::error_code ignored;
                std::filesystem::remove(tmp, ignored);
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::cerr << "kpu-run: cannot write " << path << ": " << ec.message() << "\n";
        return !ec;
    }
    // The run ended: its status (ok | failed | error), exit code and time.
    bool finish(const std::string& status, int code) {
        j["status"] = status;
        j["exit_code"] = code;
        j["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return write();
    }
};

// A path as the file it names: absolute, every link in it resolved, in any component and whether or not
// its target exists yet, and (weakly_canonical) whatever else the OS resolves in the part that exists,
// such as a Windows junction; so two paths to one file through links compare equal. Never throws (it
// runs before the run's try).
std::string resolved_path(const std::string& path) {
    // Component by component, a link expanded wherever it is, its target there or not (#709: a link in
    // a parent component, to a directory not made yet, was kept as written while the same link as the
    // last component was followed, so one place resolved two ways). A `..` applies to the path as
    // resolved so far, as the filesystem applies it.
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path in = fs::absolute(path, ec);
    if (ec) in = path;
    fs::path at = in.root_path();
    const fs::path rel = in.relative_path();   // one object: its begin() and end() must be of the same path
    std::deque<fs::path> todo(rel.begin(), rel.end());
    int hops = 0;
    while (!todo.empty()) {
        const fs::path c = todo.front();
        todo.pop_front();
        if (c.empty() || c == ".") continue;
        if (c == "..") {
            at = at.parent_path();
            continue;
        }
        const fs::path next = at / c;
        std::error_code e;
        if (hops < 40 && fs::is_symlink(fs::symlink_status(next, e)) && !e) {
            const fs::path target = fs::read_symlink(next, e);
            if (!e) {
                ++hops;
                // A relative target is relative to the directory the link is in, as the OS has it: a Windows
                // junction the walk does not expand (it is no symlink to symlink_status) is resolved first,
                // or the target would be applied to the junction's path (#711's review).
                if (!target.is_absolute()) {
                    std::error_code w;
                    const fs::path base = fs::weakly_canonical(at, w);
                    if (!w) at = base;
                }
                if (target.is_absolute()) at = target.root_path();
                const fs::path rest = target.is_absolute() ? target.relative_path() : target;
                std::vector<fs::path> parts(rest.begin(), rest.end());
                for (auto it = parts.rbegin(); it != parts.rend(); ++it) todo.push_front(*it);
                continue;
            }
        }
        at = next;
    }
    // And what the OS resolves in the part that exists: a Windows directory junction is no symlink to
    // symlink_status (file_type::junction), but weakly_canonical resolves it, as it did before #709.
    const fs::path r = fs::weakly_canonical(at, ec);
    return (ec ? at : r).lexically_normal().string();
}

// Every artifact a run writes is its own file: two destinations naming one file (by a link, a
// run directory's own included) would leave only the last written. False, with the reason on stderr,
// if two do. `run_dir`: its summary.txt and run.json are destinations too.
bool distinct_artifacts(std::vector<std::pair<std::string, std::string>> outs, const std::string& run_dir) {
    if (!run_dir.empty()) {
        outs.push_back({"the run directory's summary.txt", run_dir + "/summary.txt"});
        outs.push_back({"the run directory's run.json", run_dir + "/run.json"});
        outs.push_back({"the run directory's run.json.tmp", run_dir + "/run.json.tmp"});   // the manifest's temporary
    }
    std::vector<std::pair<std::string, std::string>> resolved;
    for (const auto& [what, path] : outs)
        if (!path.empty()) resolved.push_back({what, resolved_path(path)});
    for (std::size_t i = 0; i < resolved.size(); ++i)
        for (std::size_t k = i + 1; k < resolved.size(); ++k)
            if (resolved[i].second == resolved[k].second) {
                std::cerr << "kpu-run: " << resolved[i].first << " and " << resolved[k].first << " name the same file, "
                          << resolved[i].second << "\n";
                return false;
            }
    return true;
}

// Is this a tile-op trace: a regular file (never a link, a FIFO or a device, which an open could follow or block on)
// whose first word is the magic, KPUTILEOPS?
bool is_trace_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec))) return false;
    std::ifstream in(path, std::ios::binary);
    std::string head(std::char_traits<char>::length(serialize::kMagic) + 1, '\0');
    in.read(head.data(), static_cast<std::streamsize>(head.size()));
    head.resize(static_cast<std::size_t>(in.gcount()));
    const auto opens_with = [&](const char* m) { return head.rfind(std::string(m) + " ", 0) == 0; };
    return opens_with(serialize::kMagic);
}

// ---- a tile-op trace, run at L-B as the oracle ---------------------------------------------------
int run_tileops_program(const std::vector<std::string>& a, const std::string& program_path) {
    // What a tile-op trace's run accepts. A trace is not a program (ADR 0004 §4), and it runs at L-B,
    // which models no machine, so the timing options are refused by name, with where their
    // job went, rather than ignored.
    static const std::set<std::string> kOptions = {"--program", "--fill-inputs", "--deploy", "--level",
                                                   "--emit-tileops", "--emit-tileops-result", "--step", "--step-limit"};
    static const std::set<std::string> kDeviceFlags = {
        "--topology", "--compute-tiles", "--l3-tiles", "--dma-engines", "--block-movers", "--streamers",
        "--noc-links", "--dma-bytes-per-cycle", "--bm-bytes-per-cycle", "--str-bytes-per-cycle",
        "--noc-bytes-per-cycle", "--macs-per-cycle"};
    for (const std::string& t : a) {
        if (t.rfind("--", 0) != 0 || kOptions.count(t)) continue;
        if (t == "--streams" || t == "--timeline" || t == "--tflow")
            std::cerr << "kpu-run: " << t << " times a tile-op trace's L-T1 run, which retired: a tile-op trace "
                         "runs at L-B. Time its CSP program instead "
                         "(--program file.csp; write one with kpu-csp-gen)\n";
        else if (kDeviceFlags.count(t))
            std::cerr << "kpu-run: " << t << " left kpu-run (kpu-run-csp-programs step 5): the machine "
                         "is a deployment spec (--deploy), and a tile-op trace runs at L-B, which "
                         "models none of it\n";
        else
            std::cerr << "kpu-run: " << t << " does not apply to a tile-op trace\n";
        return 2;
    }
    std::string err;

    // Load it. A refusal must be a DIAGNOSTIC and an exit code -- never a variant crash
    // and never a silent mis-parse -- which is why read_tileops throws FormatError with a cause
    // rather than returning a half-built program.
    std::optional<TileProgram> loaded;
    serialize::LoadInfo info;
    {
        std::ifstream in(program_path, std::ios::binary);   // see --emit-tileops on binary mode
        if (!in) {
            std::cerr << "kpu-run: cannot read '" << program_path << "'\n";
            return 2;
        }
        try {
            loaded.emplace(serialize::read_tileops(in, &info));
        } catch (const std::exception& e) {
            std::cerr << "kpu-run: " << program_path << ": " << e.what() << "\n";
            return 2;
        }
    }

    // Inputs. A program that carries no values would execute on zeros and report success,
    // which is the one outcome worse than refusing.
    const bool want_fill = has_flag(a, "--fill-inputs");
    if (!info.has_values && !want_fill) {
        std::cerr << "kpu-run: " << program_path << " carries no values (VALUES none), "
                     "so its run would compute zeros. Pass --fill-inputs to "
                     "synthesize inputs, or use a file written as a test case\n";
        return 2;
    }
    if (info.has_values && want_fill) {
        std::cerr << "kpu-run: " << program_path << " carries its own values; "
                     "--fill-inputs would replace them and the run would no longer be "
                     "the one the file describes\n";
        return 2;
    }
    if (want_fill) fill_inputs(*loaded);

    // A file may carry a STREAMS record, a dataflow choice. Nothing here consumes it any more,
    // but --emit-tileops and --emit-tileops-result keep it, so the file a run writes still says what the
    // file it read said.
    const std::string dataflow = info.has_streams ? info.dataflow : std::string();
    std::string emit_path, emit_result_path, deploy_path;
    if (!arg_required(a, "--emit-tileops", emit_path, err) ||
        !arg_required(a, "--deploy", deploy_path, err) ||
        !arg_required(a, "--emit-tileops-result", emit_result_path, err)) {
        std::cerr << "kpu-run: " << err << "\n";
        return 2;
    }
    // A repeated --deploy is a sweep, which runs a CSP program: a tile-op trace runs at L-B only, where
    // every deployment computes the same values. Refused rather than reading the first.
    if (std::count(a.begin(), a.end(), std::string("--deploy")) > 1) {
        std::cerr << "kpu-run: --deploy is repeated; a tile-op trace runs at L-B on one deployment (a sweep over "
                     "deployments runs a csp 2 program)\n";
        return 2;
    }
    const bool do_step = has_flag(a, "--step");
    std::uint32_t step_limit = 40;
    if (!parse_dim(a, "--step-limit", 40, step_limit, err)) {
        std::cerr << "kpu-run: " << err << "\n";
        return 2;
    }

    // The level: L-B, the only one a tile-op trace runs at. Naming another is an error with the
    // reason, not a silent substitution.
    const std::string level_arg = arg(a, "--level", "all");
    if (level_arg != "all") {
        const auto parsed = parse_level(level_arg);
        if (!parsed) {
            std::cerr << "kpu-run: unknown --level '" << level_arg << "'\n";
            return 2;
        }
        if (!level_implemented(*parsed)) {
            std::cerr << "kpu-run: " << to_string(*parsed) << ": "
                      << not_implemented_reason(*parsed) << "\n";
            return 2;
        }
    }
    const ExecutionLevel level = ExecutionLevel::Behavioral;

    // The machine, from a spec file or the default device. L-B schedules on none of it, but a
    // run's identity names its deployment, and a multi-device one is refused by the platform.
    std::optional<platform::DeploymentSpec> deployment;
    try {
        deployment.emplace(deploy_path.empty() ? make_deployment(DeviceSpec{})
                                               : platform::read_spec_file(deploy_path));
    } catch (const std::exception& e) {
        std::cerr << "kpu-run: " << e.what() << "\n";
        return 2;
    }

    std::cout << "program  " << program_path << "\n";
    // What the FILE turned out to carry, stated rather than assumed: a test case or a kernel
    // filled here.
    std::cout << "         \"" << loaded->name() << "\"  "
              << loaded->operand_order().size() << " operands, "
              << loaded->ops().size() << " ops   values: "
              << (info.has_values ? "from file" : "synthesized (--fill-inputs)")
              << (dataflow.empty() ? "" : "   streams: " + dataflow + " (carried, not run)")
              << "\n";
    std::cout << "device   " << deployment->label()
              << "   digest " << platform::deployment_digest(*deployment) << "\n";
    std::cout << "levels   " << short_name(level);
    // Say out loud what is NOT being run, so a clean report is not mistaken for
    // full coverage.
    for (ExecutionLevel l : all_levels())
        if (!level_implemented(l))
            std::cout << "\n         (" << short_name(l) << " not run: "
                      << not_implemented_reason(l) << ")";
    // ...and what of the MACHINE is not being modelled, on one line.
    if (const auto fields = unmodelled(level, *deployment); !fields.empty()) {
        std::cout << "\n         (" << short_name(level) << " ignores: ";
        for (std::size_t i = 0; i < fields.size(); ++i)
            std::cout << (i ? ", " : "") << platform::to_string(fields[i]);
        std::cout << ")";
    }
    std::cout << "\n\n";

    // One place decides what an emitted file records, so the two emit paths cannot drift.
    auto emit_options = [&]() {
        serialize::WriteOptions opt;
        opt.include_values = true;
        if (!dataflow.empty()) opt.dataflow = dataflow;
        return opt;
    };
    auto write_file = [&](const std::string& path, const TileProgram& prog, const char* what) -> int {
        // BINARY, so the bytes do not depend on the platform that wrote them: a text-mode
        // stream on Windows would translate every \n into \r\n, and a format with a
        // byte-stability check cannot have a platform-dependent encoding.
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            std::cerr << "kpu-run: cannot write '" << path << "'\n";
            return 2;
        }
        serialize::write_tileops(out, prog, emit_options());
        out.close();
        if (!out) {
            std::cerr << "kpu-run: failed while writing '" << path << "'\n";
            return 2;
        }
        std::cout << "wrote  " << path << "  (" << what << ")\n";
        return 0;
    };

    // --emit-tileops writes the program BEFORE it executes, so the file is an input rather than a
    // snapshot of a finished run.
    if (!emit_path.empty())
        if (const int rc = write_file(emit_path, *loaded, "test case, inputs inline")) return rc;

    // EVERY RUN GOES THROUGH THE PLATFORM (#282 increment 4): it takes the initial state as an
    // argument, so the run identity is complete.
    std::optional<platform::VirtualPlatform> vp;
    platform::ProgramHandle handle;
    std::optional<platform::StateSnapshot> initial;
    TileProgram result;
    try {
        vp.emplace(*deployment);
        handle = vp->load_program(*loaded);
        initial.emplace(vp->snapshot());
        const auto r = vp->run(handle, level, *initial);
        result = vp->program(handle);
        std::cout << "run id   " << r.identity.str() << "\n\n";
        print_run(r.outcome);
    } catch (const std::exception& e) {
        std::cerr << "kpu-run: " << e.what() << "\n";
        return 2;
    }

    // --step: walk the program at L-B, THROUGH THE PLATFORM (#282 increment 5). step_begin()
    // restores the snapshot first, so a stepped walk has the same identity a run does, and
    // each step EXECUTES one op.
    if (do_step) {
        std::optional<platform::VirtualPlatform::Cursor> cur;
        try {
            cur.emplace(vp->step_begin(handle, level, *initial));
        } catch (const std::exception& e) {
            std::cerr << "kpu-run: " << e.what() << "\n";
            return 2;
        }
        std::cout << "\nstepping " << short_name(level) << ": " << cur->size()
                  << " steps (re-executed one op at a time)"
                  << (step_limit && cur->size() > step_limit
                          ? ", showing the first " + std::to_string(step_limit)
                          : "")
                  << "\n";
        std::size_t shown = 0;
        // The limit is checked BEFORE advancing, because a step is not free: step() APPLIES
        // the next op, so testing afterwards executed one more op than it showed.
        while (!step_limit || shown < step_limit) {
            if (!cur->step()) break;
            std::cout << "  " << std::setw(5) << std::right << cur->position() << "  "
                      << std::left << describe(cur->current(), false) << "\n";
            ++shown;
        }
        // Report where it stopped, so "stop after n steps" is checkable from outside.
        std::cout << "  stopped after " << cur->position() << " of " << cur->size()
                  << " steps\n";
    }

    // A tile-op trace is the oracle: its L-B values are the reference other levels answer to, so
    // there is nothing here to compare them against, and the result is written as it stands.
    std::cout << "\nL-B ran the oracle; a tile-op trace has no other level to compare with\n";
    if (!emit_result_path.empty())
        if (const int rc = write_file(emit_result_path, result, "results, from L-B")) return rc;
    return 0;
}

// ---- a program bound to a mesh (docs/plans/domain-flow-level2-and-machine-runs.md step 1) ------
//
// A dcsp program on the deployment's DMM machine, through machine_run.hpp: the same run and records
// the tests' fixtures use. Exit 0 when every tile matches L-B's, 1 when the run fails or a tile
// differs (the records are still written, to debug it), 2 on a usage error.
// The one bound format (csp 2, #758): a file whose text starts `csp 2`, or one named .dcsp (its files keep the
// name until the migration, #762). A structured program starts `csp 1.x`.
bool is_dcsp(const std::string& path) {
    if (ends_with(path, ".dcsp")) return true;
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    try {   // the reader's own tokens: comments and line breaks are skipped as it skips them
        const std::vector<csp::lang::Token> t = csp::lang::lex(text.str());
        return t.size() >= 2 && t[0].kind == csp::lang::Token::Kind::Ident && t[0].text == "csp" && t[1].text == "2";
    } catch (const csp::lang::SyntaxError&) {
        return false;   // not text the reader lexes: the structured reader reports it
    }
}

// --aflow's <spec> (#836): "on", or comma-separated node=<n> (repeated for more nodes), from=<clock>, to=<clock> and
// cap=<MB>. Node 0, the whole run and 256 MB when not given.
bool parse_aflow(const std::string& spec, sw::kpu::cycle::AflowWindow& w, std::string& err) {
    if (spec == "on") return true;
    const auto number = [&](const std::string& key, const std::string& v, std::uint64_t& out) {
        if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 12) {
            err = key + "='" + v + "' is not a non-negative integer";
            return false;
        }
        out = std::stoull(v);
        return true;
    };
    bool nodes = false, from = false, to = false, cap = false;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const std::size_t eq = item.find('=');
        const std::string key = item.substr(0, eq), val = eq == std::string::npos ? "" : item.substr(eq + 1);
        std::uint64_t v = 0;
        if (eq == std::string::npos || !(key == "node" || key == "from" || key == "to" || key == "cap")) {
            err = "'" + item + "' is not one of node=<n>, from=<clock>, to=<clock>, cap=<MB> (or the whole spec \"on\")";
            return false;
        }
        if (!number(key, val, v)) return false;
        if (key == "node") {
            if (!nodes) w.nodes.clear();
            nodes = true;
            if (v > 0xFFFFFFFFull) { err = "node=" + val + " is out of range"; return false; }
            if (std::find(w.nodes.begin(), w.nodes.end(), std::uint32_t(v)) != w.nodes.end()) {
                err = "node=" + val + " is given twice";
                return false;
            }
            w.nodes.push_back(static_cast<std::uint32_t>(v));
            continue;
        }
        bool& seen = key == "from" ? from : key == "to" ? to : cap;
        if (seen) { err = key + " is given twice"; return false; }
        seen = true;
        if (key == "from") w.from = v;
        else if (key == "to") w.to = v;
        else {
            if (v == 0) { err = "cap=0: a record of no bytes"; return false; }
            w.cap_bytes = v << 20;
        }
    }
    if (spec.empty() || spec.back() == ',' || spec.front() == ',') { err = "'" + spec + "' has an empty item"; return false; }
    if (w.from >= w.to) { err = "from=" + std::to_string(w.from) + " is not before to=" + std::to_string(w.to); return false; }
    return true;
}

// One action, as --step names it: "load A[0,0] to l3[0]:0", "call gemm to C[0,0] at l2[0]:5".
std::string describe_action(const csp::MeshAction& a) {
    using K = csp::MeshAction::Kind;
    std::string s;
    switch (a.kind) {
        case K::Load: s = "load"; break;
        case K::Push: s = "push"; break;
        case K::Feed: s = "feed"; break;
        case K::Drain: s = "drain"; break;
        case K::Store: s = "store"; break;
        case K::Call: s = "call " + a.op + (a.accumulate ? " (accumulate)" : ""); break;
        case K::Stream: s = "stream"; break;
        case K::Collect: s = "collect"; break;
    }
    if (a.kind == K::Call) {
        if (!a.tile.operand.empty()) s += " to " + a.tile.to_string();
        if (a.to) s += " at " + a.to->to_string();
        return s;
    }
    s += " " + a.tile.to_string();
    if (a.from) s += " from " + a.from->to_string();
    if (a.to) s += " to " + a.to->to_string();
    return s;
}

// --step's walk: one line a step, up to `limit` (0: every step), then where it stopped.
// A tile-flow bundle that holds only what its writer writes (write_tflow: the manifest, the tables, the pyramid) and
// bind.py's binding.json, each a regular file of one link: the run's own to remove or rewrite. A kpu-tflow manifest beside anything
// else is not (CodeRabbit on #286: removing the bundle took unrelated files with it).
bool tflow_only_its_own(const std::string& dir) {
    static const std::set<std::string> kFiles = {"manifest.json", "lod.json", "lod.bin", "binding.json", "residency.bin",
                                                 "transit.bin", "compute.bin", "op_tiles.bin", "l2_residency.bin",
                                                 "chain.bin", "transaction.bin"};
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto st = it->symlink_status(ec);
        if (ec || !std::filesystem::is_regular_file(st) || !kFiles.count(it->path().filename().string())) return false;
        // A file linked elsewhere is shared with something else: rewriting it would change that too (CodeRabbit on #936).
        std::error_code lec;
        if (it->hard_link_count(lec) > 1 || lec) return false;
    }
    return !ec;
}

void print_steps(csp::MeshStepper* st, const std::string& note, ExecutionLevel level, std::uint32_t limit) {
    const bool lt2 = level == ExecutionLevel::ResourceTransactional;
    std::cout << "\nstepping " << short_name(level);
    if (!st) {
        std::cout << ": not stepped: " << note << "\n";
        return;
    }
    std::cout << ": " << st->size() << " steps (" << (lt2 ? "a resource transaction" : "an action, executed") << " a step)"
              << (limit && st->size() > limit ? ", showing the first " + std::to_string(limit) : "") << "\n";
    // The limit is checked BEFORE advancing: a step is not free, it executes.
    while (!limit || st->position() < limit) {
        if (!st->step()) break;
        const csp::MeshStep& s = st->current();
        std::ostringstream line;
        line << "  " << std::setw(5) << std::right << st->position() << "  ";
        if (lt2 && s.txn) {
            const auto& t = s.txn->txn;
            line << "@" << std::left << std::setw(10) << std::fixed << std::setprecision(2) << s.at << " "
                 << t.resource.to_string() << " " << csp::name(t.verb) << " block " << t.block + 1 << "/" << t.blocks
                 << " of " << t.tile.to_string() << (t.side ? " (side)" : "") << ", "
                 << csp::DistributedTransactional::name(t.leg) << " of " << st->where(s.action);
            for (const std::size_t k : s.applied)
                line << "\n" << std::string(16, ' ') << "ran " << st->where(k) << ": " << describe_action(st->program().actions.at(k));
        } else {
            line << st->where(s.action) << ": " << describe_action(st->program().actions.at(s.action));
        }
        std::cout << line.str() << "\n";
    }
    std::cout << "  stopped after " << st->position() << " of " << st->size() << " steps\n";
}

// One deployment's row in a sweep (#782): what each level gave, as the run's summary states it. A level that did not run,
// or was not timed, says so; one that failed reads FAILED. The run's exit code is the sweep's to keep.
struct SweepRow {
    std::string deploy, device, lt1 = "-", lt2 = "-", lca = "-";
};

int run_dcsp_sweep(const std::vector<std::string>& a, const std::string& path, const std::vector<std::string>& deploys);

int run_dcsp_program(const std::vector<std::string>& a, const std::string& path, SweepRow* row = nullptr) {
    // The one program format, csp 2: its inputs (synthesized, or a tile-op trace file's) and its trace outputs, written only after
    // every level agreed. (A flat program came here translated onto a 1x1 mesh until the flat format retired: the
    // one-format migration's M5-3b.)
    static const std::set<std::string> kOptions = {"--program", "--deploy", "--run-dir", "--bin-ps", "--inputs",
                                                   "--emit-tileops", "--emit-tileops-kernel", "--emit-tileops-result",
                                                   "--aflow", "--level", "--step", "--step-limit"};
    for (const std::string& t : a) {
        if (t.rfind("--", 0) != 0 || kOptions.count(t)) continue;
        std::cerr << "kpu-run: " << t << " does not apply to a csp 2 program, which takes --deploy, --level, --run-dir, "
                     "--bin-ps, --inputs, --aflow, --step, --step-limit and --emit-tileops*\n";
        return 2;
    }
    std::string err, run_dir, inputs_path, emit_result, emit_trace, emit_kernel, aflow_spec, level_arg;
    std::vector<std::string> deploys;
    std::uint32_t bin_ps = 1000;   // the XUE series' bin (#715: a dcsp run had no option for it)
    std::uint32_t step_limit = 40;  // --step's steps shown (0: every one)
    if (!arg_all(a, "--deploy", deploys, err) || !arg_required(a, "--run-dir", run_dir, err) ||
        !parse_dim(a, "--step-limit", 40, step_limit, err) ||
        !parse_dim(a, "--bin-ps", 1000, bin_ps, err) || !arg_required(a, "--inputs", inputs_path, err) ||
        !arg_required(a, "--emit-tileops-result", emit_result, err) || !arg_required(a, "--emit-tileops", emit_trace, err) ||
        !arg_required(a, "--emit-tileops-kernel", emit_kernel, err) || !arg_required(a, "--aflow", aflow_spec, err) ||
        !arg_required(a, "--level", level_arg, err)) {
        std::cerr << "kpu-run: " << err << "\n";
        return 2;
    }
    // The level (#283): every level by default; a named one runs beside L-B, which always runs, since it is the oracle
    // the others' values answer to and the one place the program becomes a tile-op trace.
    if (std::count(a.begin(), a.end(), std::string("--level")) > 1) {
        std::cerr << "kpu-run: --level is given twice; a run times every level, or the one it names\n";
        return 2;
    }
    // Absent, or all: every level. A value given empty (`--level "$LEVEL"` unset) is not all: it is refused below.
    std::optional<ExecutionLevel> only;
    if (sw::kpu::program::driver::arg_present(a, "--level") && level_arg != "all") {
        only = parse_level(level_arg);
        if (!only) {
            std::cerr << "kpu-run: unknown --level '" << level_arg << "': behavioral, block-sequential, "
                         "resource-transactional, cycle-accurate or all\n";
            return 2;
        }
    }
    const auto runs = [&](ExecutionLevel l) { return !only || *only == l; };
    const std::string not_selected =
        only ? std::string("--level ") + to_string(*only) + " selects " + short_name(*only) + " only" : std::string();
    std::optional<sw::kpu::cycle::AflowWindow> aflow;
    if (std::count(a.begin(), a.end(), std::string("--aflow")) > 1) {   // one spec: node= repeats inside it
        std::cerr << "kpu-run: --aflow is given twice; name every node in one spec (--aflow node=0,node=1)\n";
        return 2;
    }
    if (sw::kpu::program::driver::arg_present(a, "--aflow")) {
        if (run_dir.empty()) {
            std::cerr << "kpu-run: --aflow writes into the run directory: it needs --run-dir\n";
            return 2;
        }
        aflow.emplace();
        if (!parse_aflow(aflow_spec, *aflow, err)) {
            std::cerr << "kpu-run: --aflow: " << err << "\n";
            return 2;
        }
    }
    if (bin_ps == 0) {
        std::cerr << "kpu-run: --bin-ps: an XUE bin is at least 1 ps\n";
        return 2;
    }
    if (deploys.empty()) {
        std::cerr << "kpu-run: a csp 2 program needs --deploy: the DMM machine it runs on (a dmm_mesh deployment, such as "
                     "tests/program/deploy/kpu_dmm_1x1.json)\n";
        return 2;
    }
    // Several: a sweep (#782), one run a deployment, each in its own run directory. (#704: the first was run and the
    // others ignored, before a sweep ran them all.)
    if (deploys.size() > 1) return run_dcsp_sweep(a, path, deploys);
    const std::string& deploy_path = deploys.front();
    std::ifstream in(path);
    if (!in) {
        std::cerr << "kpu-run: cannot read " << path << "\n";
        return 2;
    }
    std::stringstream text;
    text << in.rdbuf();
    std::optional<platform::DeploymentSpec> spec;
    csp::DistributedProgram p;
    try {
        spec.emplace(platform::read_spec_file(deploy_path));
        // A csp 2 program runs on a mesh deck: the one deck format (M3d, decided 2026-12-05). A deployment of several
        // devices is refused for that below, first.
        if (spec->devices.size() == 1)
            for (const auto& dv : spec->devices)
                if (dv.topology != "dmm_mesh") {
                    std::cerr << "kpu-run: " << deploy_path << " is a '" << dv.topology << "' deployment; a csp 2 program "
                              << "runs on a mesh (a dmm_mesh deployment), such as the 1x1 mesh "
                                 "tests/program/deploy/kpu_dmm_1x1.json\n";
                    return 2;
                }
        p = csp::lang::parse_distributed(text.str());
    } catch (const std::exception& e) {
        std::cerr << "kpu-run: " << e.what() << "\n";
        return 2;
    }
    // The inputs: csp 2's synthesized ones, or a trace's values (--inputs), each operand the program reads taken
    // from the file, shaped and typed as the program declares it. An operand the program only writes (an `out`, a
    // temp, LU's pivot) may be absent: it keeps its synthesized start.
    // Synthesized: an operand's number system the numeric registry does not know throws here (CodeRabbit on #796: it
    // left the runner and aborted).
    TileProgram inputs;
    try {
        inputs = csp::distributed_inputs(p, 1);
    } catch (const std::exception& e) {
        std::cerr << "kpu-run: " << e.what() << "\n";
        return 2;
    }
    std::string inputs_note = "synthesized";
    if (!inputs_path.empty()) {
        try {
            std::ifstream vin(inputs_path, std::ios::binary);
            if (!vin) {
                std::cerr << "kpu-run: cannot read '" << inputs_path << "'\n";
                return 2;
            }
            serialize::LoadInfo vinfo;
            const TileProgram values = serialize::read_tileops(vin, &vinfo);
            if (!vinfo.has_values) {
                std::cerr << "kpu-run: " << inputs_path << " carries no values (VALUES none)\n";
                return 2;
            }
            for (const csp::MeshOperand& o : p.operands) {
                auto& t = inputs.operand(o.name);
                if (!values.has_operand(o.name)) {
                    if (o.io == "in" || o.io == "inout") {
                        std::cerr << "kpu-run: " << inputs_path << " has no operand '" << o.name << "', which the program reads\n";
                        return 2;
                    }
                    continue;
                }
                const auto& v = values.operand(o.name);
                if (v.rows != t.rows || v.cols != t.cols || v.tile_rows != t.tile_rows || v.tile_cols != t.tile_cols ||
                    v.type != t.type || v.values.size() != t.values.size()) {
                    std::cerr << "kpu-run: " << inputs_path << ": operand '" << o.name << "' is " << v.type << " " << v.rows
                              << "x" << v.cols << " in " << v.tile_rows << "x" << v.tile_cols << " tiles; the program declares "
                              << t.type << " " << t.rows << "x" << t.cols << " in " << t.tile_rows << "x" << t.tile_cols
                              << " tiles\n";
                    return 2;
                }
                t.values = v.values;
            }
            inputs_note = "from " + inputs_path;
        } catch (const std::exception& e) {
            std::cerr << "kpu-run: " << e.what() << "\n";
            return 2;
        }
    }
    if (spec->devices.size() != 1) {   // #704: device 0 was run and the others ignored
        std::cerr << "kpu-run: the deployment has " << spec->devices.size()
                  << " devices; multi-device execution is not implemented\n";
        return 2;
    }
    const platform::DeviceSpecification& device = spec->device(0);
    if (row) row->device = device.name;
    if (aflow)
        for (std::uint32_t n : aflow->nodes)
            if (n >= p.node_count()) {
                std::cerr << "kpu-run: --aflow: node " << n << " is not in the program's " << p.node_count() << "-node mesh\n";
                return 2;
            }
    // --step (#781; #283 step 5): walk the program a step at a time, at L-B (an action a step, the default) or at
    // the level --level names when it steps (L-T2: a resource transaction a step). A level that does not step is a
    // usage error, refused before anything runs. A program the stepper cannot walk is reported with the steps, and
    // the run reports it as it fails.
    const bool do_step = has_flag(a, "--step");
    if (!do_step && sw::kpu::program::driver::arg_present(a, "--step-limit")) {
        std::cerr << "kpu-run: --step-limit limits --step, which is not given\n";
        return 2;
    }
    std::unique_ptr<csp::MeshStepper> stepper;
    std::string step_note;
    const ExecutionLevel step_level = only ? *only : ExecutionLevel::Behavioral;
    if (do_step) {
        try {
            stepper = csp::make_mesh_stepper(step_level, p, inputs, device);
        } catch (const std::invalid_argument& e) {
            std::cerr << "kpu-run: --step: " << e.what() << "\n";
            return 2;
        } catch (const std::exception& e) {
            step_note = e.what();
        }
    }
    // The trace outputs, each its own file, and none of them a file the run directory holds or lies inside one of its
    // bundles: checked before anything is written (local review of M3d-2a: --emit-tileops and --emit-tileops-result naming one
    // file wrote the trace over the results, and exit 0).
    const std::vector<std::pair<std::string, std::string>> emits = {
        {"--emit-tileops", emit_trace}, {"--emit-tileops-kernel", emit_kernel}, {"--emit-tileops-result", emit_result}};
    if (run_dir.empty() && !distinct_artifacts(emits, "")) return 2;
    std::optional<RunManifest> manifest;
    if (!run_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(run_dir, ec);
        if (ec) {
            std::cerr << "kpu-run: cannot create " << run_dir << ": " << ec.message() << "\n";
            return 2;
        }
        // Its fixed paths, resolved, before anything is written (#704: structure.json linked to
        // summary.txt was overwritten by the summary).
        // The bundles it writes: the machine's, L-T1's, and every DMA engine's memory-flow record (CodeRabbit on #789:
        // engine 1's was left out, so counters.json linked into it passed).
        std::vector<std::string> bundles = {"dflow", "xue", "lb.dflow", "tflow", "lt2.tflow", "aflow", "aflow.tmp"};
        for (std::uint32_t e = 0; e < std::max<std::uint32_t>(device.dma.engines, 1); ++e)
            bundles.push_back(sw::kpu::cycle::mflow_artifact(e).second);
        std::vector<std::pair<std::string, std::string>> outs = {
            {"the run directory's structure.json", run_dir + "/structure.json"},
            {"the run directory's counters.json", run_dir + "/counters.json"},
            {"the run directory's trace.tileops", run_dir + "/trace.tileops"},
            {"the run directory's trace.tileops.tmp", run_dir + "/trace.tileops.tmp"}};
        outs.insert(outs.end(), emits.begin(), emits.end());
        for (const std::string& b : bundles) outs.push_back({"the run directory's " + b, run_dir + "/" + b});
        if (!distinct_artifacts(outs, run_dir)) return 2;
        // Nor may a file destination lie inside a bundle (#707): structure.json linked to
        // dflow/manifest.json would replace the bundle's manifest after the bundle is written.
        std::vector<std::pair<std::string, std::string>> files;   // what it is, where
        for (const char* file : {"structure.json", "summary.txt", "run.json", "run.json.tmp", "counters.json", "trace.tileops",
                                 "trace.tileops.tmp"})
            files.push_back({std::string("the run directory's ") + file, run_dir + "/" + file});
        for (const auto& [what, path] : emits)
            if (!path.empty()) files.push_back({what + " " + path, path});
        for (const std::string& bundle : bundles) {
            const std::filesystem::path in = resolved_path(run_dir + "/" + bundle);
            for (const auto& [file, path] : files) {
                const std::filesystem::path at = resolved_path(path);
                const auto rel = at.lexically_relative(in);
                if (!rel.empty() && *rel.begin() != ".." && rel != ".") {
                    std::cerr << "kpu-run: " << file << " names a file inside the run directory's " << bundle
                              << " bundle (" << at.string() << "), which the run writes whole\n";
                    return 2;
                }
            }
            // Nor a bundle inside another (local review of #789): a sibling's removal of its stale bundle would take it.
            for (const std::string& other : bundles) {
                if (other == bundle) continue;
                const std::filesystem::path at = resolved_path(run_dir + "/" + other);
                const auto rel = at.lexically_relative(in);
                if (!rel.empty() && *rel.begin() != ".." && rel != ".") {
                    std::cerr << "kpu-run: the run directory's " << other << " lies inside its " << bundle << " bundle ("
                              << at.string() << "), which the run writes or removes whole\n";
                    return 2;
                }
            }
        }
        // The bundles a run removes when it has no record for them (L-B's, and an engine's memory flow) are its own:
        // absent, empty, or a bundle of their kind from an earlier run. Anything else is refused before anything is
        // written, so a run never removes what it cannot identify as its own (local review of M3d-2b-2).
        // The PE-array dataflow record (#836) and its temporary are the run's the same way, whether or not it asks for
        // one: written, or removed (CodeRabbit's local review of #836 PR 1: a foreign aflow/ was found only after
        // run.json and the other records had been replaced, and a foreign aflow.tmp/ was removed).
        for (const std::string& b : bundles) {
            const bool mflow = b.size() > 6 && b.compare(b.size() - 6, 6, ".mflow") == 0;
            const bool aflow_bundle = b == "aflow" || b == "aflow.tmp";
            if (b != "lb.dflow" && !mflow && !aflow_bundle) continue;
            const std::string want = mflow ? "kpu-mflow" : aflow_bundle ? "kpu-aflow" : "kpu-dflow";
            const std::string k = sw::kpu::cycle::bundle_kind(run_dir + "/" + b);
            if (k != "absent" && k != "empty" && k != want) {
                std::cerr << "kpu-run: the run directory's " << b << " holds something that is not a " << want
                          << " bundle; the run writes and removes only its own records there. Move it, or use another "
                             "--run-dir\n";
                return 2;
            }
        }
        // The machine's records are the run's the same way (#872): written when L-CA runs, else removed, so an earlier
        // run's die, values and counters are never left beside this run's. dflow/, xue/, structure.json and
        // counters.json too, then: anything there that is not the run's own kind is refused before anything is written.
        if (const std::string f = sw::kpu::cycle::foreign_machine_record(run_dir, device.dma.engines); !f.empty()) {
            std::cerr << "kpu-run: the run directory's " << f << " is not a record this run writes; the run writes and "
                         "removes only its own records there. Move it, or use another --run-dir\n";
            return 2;
        }
        // trace.tileops is the run's too: written when L-B made a trace that replays, else removed, so a stale trace
        // from an earlier run is never left beside this one's records. Anything there that is not a trace is refused.
        {
            std::error_code lec;
            if (std::filesystem::exists(std::filesystem::symlink_status(run_dir + "/trace.tileops", lec)) &&
                !is_trace_file(run_dir + "/trace.tileops")) {
                std::cerr << "kpu-run: the run directory's trace.tileops is not a tile-op trace; the run writes and "
                             "removes only its own records there. Move it, or use another --run-dir\n";
                return 2;
            }
            // Its temporary: a stale one is a regular file the run removes; a link, a FIFO or a directory there is not
            // the run's, and writing through it would change what it points at (CodeRabbit on #833).
            const std::filesystem::file_status tst = std::filesystem::symlink_status(run_dir + "/trace.tileops.tmp", lec);
            if (std::filesystem::exists(tst) && !std::filesystem::is_regular_file(tst)) {
                std::cerr << "kpu-run: the run directory's trace.tileops.tmp is not a regular file; the run writes and "
                             "removes only its own records there. Move it, or use another --run-dir\n";
                return 2;
            }
        }
        manifest.emplace(run_dir, a, device.name, "dmm");
        manifest->j["program"] = p.name;
        manifest->j["bin_ps"] = bin_ps;   // what xue/ was asked for; check_run_dir.py holds the record to it
        if (!manifest->write()) return 2;
    }
    // L-T1 (the one-format migration's M3b): the tile-level view, at today's L-T1 tile-move costs, timed in the
    // order L-B runs the program; its record (tflow/) is the tile-flow view's. It runs before L-CA, so a program L-CA
    // refuses (the bound LU's trsm, until LU's steps 6-7) still has its tile view. A program with calls L-T1 has no
    // cost for yet (a reduction, a box filter) says so, and the run goes on.
    // Its values (#795), applied in its own timed order, are checked against L-B's, every slot and DRAM bit for bit,
    // as L-CA's are: a difference, or a schedule its values cannot run in, fails the run (exit 1).
    std::optional<record::TileFlowRecord> tflow;
    std::string lt1_line, lt1_bad;
    if (!runs(ExecutionLevel::BlockSequential)) lt1_line = "  L-T1  not run: " + not_selected + "\n";
    else try {
        const TileProgram& in = inputs;
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        csp::DistributedTransactional lt(spec->device_view(0));
        const auto lt1 = lt.run(p, in, lb.executed());
        if (row) row->lt1 = std::to_string(lt1.makespan);
        std::ostringstream o;
        o << "  L-T1  makespan " << lt1.makespan << " cycles, " << lt1.legs << " tile moves and computes, " << lt1.chains
          << " chains (uncalibrated)\n";
        std::vector<std::string> diffs;
        if (lt.value_failure().empty()) diffs = csp::value_differences(lt.values(), lb.values());
        if (!lt.value_failure().empty()) lt1_bad = lt.value_failure();
        else if (!diffs.empty()) lt1_bad = "L-T1's values: " + diffs.front();
        if (lt1_bad.empty()) {
            o << "  L-T1's values, applied in its timed order, match L-B's in every slot and in DRAM\n";
        } else {
            o << "  FAILED: " << lt1_bad << "\n";
            for (std::size_t i = 1; i < diffs.size() && i < 20; ++i) o << "          " << diffs[i] << "\n";
        }
        lt1_line = o.str();
        // Its record is the view's, not a check: a record it cannot build is noted, and the run goes on (as before #871).
        if (manifest) try {
            tflow = record::build_csp2_record(p, lt, in, *spec, 0);
        } catch (const std::exception& e) {
            lt1_line += std::string("  L-T1's record (tflow/) is not built: ") + e.what() + "\n";
        }
    } catch (const csp::NotTimed& e) {
        lt1_line = std::string("  L-T1  not timed: ") + e.what() + "\n";
    } catch (const std::exception& e) {   // not a cost it lacks: a schedule it cannot run, which fails the run
        lt1_bad = e.what();
        lt1_line = std::string("  FAILED: ") + lt1_bad + "\n";
    }
    // L-T2 (#283): L-T1's schedule, each leg's transactions (64-byte blocks, read and write per resource, push into the
    // compute tile) timed on the deployment's resources. Its values, applied in its own timed order, are checked
    // against L-B's as L-T1's are: a difference, or a schedule its values cannot run in, fails the run (exit 1).
    std::string lt2_line, lt2_bad;
    std::optional<record::TileFlowRecord> tflow_lt2;   // its record (lt2.tflow/): L-T2's resources and transactions (#286)
    if (!runs(ExecutionLevel::ResourceTransactional)) lt2_line = "  L-T2  not run: " + not_selected + "\n";
    else try {
        const TileProgram& in = inputs;
        csp::DistributedBehavioral lb;
        lb.run(p, in);
        csp::DistributedResource lt(spec->device(0));
        const auto lt2 = lt.run(p, in, lb.executed());
        if (row) row->lt2 = std::to_string(lt2.makespan);
        std::ostringstream o;
        o << "  L-T2  makespan " << lt2.makespan << " cycles, " << lt.transactions().size() << " resource transactions in "
          << lt2.legs << " tile moves and computes (uncalibrated)\n";
        // Its busiest resources: each one's time on its ports over the makespan's, the three highest.
        std::vector<std::pair<double, std::string>> busiest;
        for (const auto& [r, u] : lt.use())
            if (lt2.makespan > 0 && u.busy > 0.0)
                busiest.emplace_back(u.busy / (static_cast<double>(lt.resources().ports(r)) * lt2.makespan), r.to_string());
        std::sort(busiest.begin(), busiest.end(), [](const auto& x, const auto& y) {
            return x.first != y.first ? x.first > y.first : x.second < y.second;
        });
        if (!busiest.empty()) {
            o << "  L-T2's busiest resources:";
            for (std::size_t i = 0; i < busiest.size() && i < 3; ++i)
                o << (i ? ", " : " ") << busiest[i].second << " " << std::fixed << std::setprecision(1)
                  << 100.0 * busiest[i].first << "%";
            o << "\n";
        }
        std::vector<std::string> diffs;
        if (lt.value_failure().empty()) diffs = csp::value_differences(lt.values(), lb.values());
        if (!lt.value_failure().empty()) lt2_bad = lt.value_failure();
        else if (!diffs.empty()) lt2_bad = "L-T2's values: " + diffs.front();
        if (lt2_bad.empty()) {
            o << "  L-T2's values, applied in its timed order, match L-B's in every slot and in DRAM\n";
        } else {
            o << "  FAILED: " << lt2_bad << "\n";
            for (std::size_t i = 1; i < diffs.size() && i < 20; ++i) o << "          " << diffs[i] << "\n";
        }
        lt2_line = o.str();
        // Its record, as L-T1's is: the view's, not a check, so one it cannot build is noted and the run goes on.
        if (manifest) try {
            tflow_lt2 = record::build_csp2_lt2_record(p, lt, in, *spec, 0);
        } catch (const std::exception& e) {
            lt2_line += std::string("  L-T2's record (lt2.tflow/) is not built: ") + e.what() + "\n";
        }
    } catch (const csp::NotTimed& e) {
        lt2_line = std::string("  L-T2  not timed: ") + e.what() + "\n";
    } catch (const std::exception& e) {   // as L-T1's: a resource the deployment lacks fails the run (CodeRabbit on #871)
        lt2_bad = e.what();
        lt2_line = std::string("  FAILED: ") + lt2_bad + "\n";
    }
    // Its record, beside the machine's, or alone when L-CA refused: a failure to write it is noted, and the run keeps
    // what it has (local review of M3b-2). The name it is written under, or empty.
    // A run with no record of its own (L-T1 not selected by --level, or not timed) removes an earlier run's tflow/, so a
    // viewer opened on the directory never shows another run's tiles (CodeRabbit's local review of #283 step 3). Only
    // a tile-flow bundle, or an empty directory, is removed: anything else there is left as it is.
    // L-T2's record (lt2.tflow/, #286) is written and removed by the same rule, under its own name.
    const auto write_record = [&](const std::optional<record::TileFlowRecord>& rec, const std::string& name,
                                  const char* level, std::string& note) -> bool {
        // Removed or written only when it is the run's own: absent, empty, or a tile-flow bundle holding only its writer's
        // files. Anything else is left as it is, and noted (CodeRabbit's local review of #286: write_tflow would add the
        // record's files beside whatever is there; CodeRabbit on #286: removing it took unrelated files with it).
        const std::string at = run_dir + "/" + name, k = sw::kpu::cycle::bundle_kind(at);
        const bool own = k == "absent" || k == "empty" || (k == "kpu-tflow" && tflow_only_its_own(at));
        if (!rec) {
            if (k == "absent") return false;
            if (!own) {
                note += "  the earlier " + name + "/ is not removed: it holds files a tile-flow record does not, which "
                        "the run leaves as they are\n";
                return false;
            }
            std::error_code ec;
            std::filesystem::remove_all(at, ec);
            if (ec) note += "  the earlier run's " + name + "/ is not removed: " + ec.message() + "\n";
            return false;
        }
        if (!own) {
            note += std::string("  ") + level + "'s record (" + name + "/) is not written: the run directory's " + name +
                    " holds something that is not a kpu-tflow bundle of its own files, which the run leaves as it is\n";
            return false;
        }
        try {
            record::write_tflow(*rec, run_dir + "/" + name);
            return true;
        } catch (const std::exception& e) {
            note += std::string("  ") + level + "'s record (" + name + "/) is not written: " + e.what() + "\n";
            return false;
        }
    };
    // Both records, into the run's artifacts (tflow, lt2_tflow): the notes of any not written.
    const auto write_tflow_records = [&](nlohmann::json& arts, std::string& note) {
        if (write_record(tflow, "tflow", "L-T1", note)) arts["tflow"] = "tflow";
        if (write_record(tflow_lt2, "lt2.tflow", "L-T2", note)) arts["lt2_tflow"] = "lt2.tflow";
    };
    std::string tileops_artifact;   // trace.tileops, once it is written (below): a run that fails after keeps it
    bool lca_started = false;       // L-CA was attempted: a failure from here on is L-CA's own (the sweep's cell)
    // The sweep's L-T1 and L-T2 cells: a level's makespan, or why it has none. Applied when the run's summary is made,
    // and by a run that fails before it (fail, below), so no cell is left without its state (CodeRabbit on #933).
    const auto lt_cells = [&] {
        if (!row) return;
        const auto cell = [](std::string& c, bool ran, const std::string& line, const std::string& bad) {
            if (!bad.empty()) c = "FAILED";
            else if (!ran) c = line.find("not run") != std::string::npos ? "not run" : "not timed";
        };
        cell(row->lt1, row->lt1 != "-", lt1_line, lt1_bad);
        cell(row->lt2, row->lt2 != "-", lt2_line, lt2_bad);
    };
    const auto fail = [&](const std::string& why, int code) {
        lt_cells();
        // L-CA failed, or the run never reached it (a failed write before it; --level without it): CodeRabbit on #933.
        if (row && row->lca == "-") row->lca = lca_started ? "FAILED" : "not run";
        std::cerr << "kpu-run: " << why << "\n";
        std::cout << lt1_line << lt2_line;
        if (manifest) {
            std::string note;
            if (!tileops_artifact.empty()) manifest->j["artifacts"] = {{"tileops", tileops_artifact}};
            if (!manifest->j.contains("artifacts")) manifest->j["artifacts"] = nlohmann::json::object();
            write_tflow_records(manifest->j["artifacts"], note);
            if (manifest->j["artifacts"].contains("tflow"))
                std::cout << "  run directory: " << run_dir << " (its tile-flow record, tflow/: open it with tools/debug-server)\n";
            std::cout << note;
            // A failed run names no machine records, so it leaves none of an earlier run's either (#872; CodeRabbit's
            // local review: a failed trace output returned before the removal). They were checked to be the run's own
            // before the first write.
            try {
                sw::kpu::cycle::remove_machine_records(run_dir, device.dma.engines);
            } catch (const std::exception& e) {
                std::cerr << "kpu-run: " << e.what() << "\n";
            }
            manifest->j["error"] = why;
            manifest->finish("error", code);
        }
        return code;
    };
    // L-B's tile-op trace and its replay (distributed_tileops.hpp, M3a): a value check beside L-CA's and L-T1's on every
    // run, and beside L-T1's the only one when L-CA does not run (fp32 gemm, #794). A program with no
    // tile-op form (a gather's rows) has none, and says so.
    const csp::TileOpsCheck tc = csp::check_tileops(p, inputs);
    const std::optional<TileProgram>& trace = tc.trace;
    const std::optional<TileProgram>& lb_result = tc.lb_result;
    const std::string& replay_bad = tc.bad;
    const std::string& trace_note = tc.no_trace;
    // The run directory's trace.tileops: L-B's tile-op trace, values inline, once its replay reproduced L-B
    // (docs/02-simulation/l0-trace-format.md). Written now, before L-CA, since it is L-B's whatever the machine does,
    // through a temporary, so a failed write never leaves a partial trace.tileops; else an earlier run's is removed.
    if (manifest) {
        const std::string tileops_file = run_dir + "/trace.tileops", tileops_tmp = run_dir + "/trace.tileops.tmp";
        std::error_code ec;
        if (trace && replay_bad.empty()) {
            // A fresh file, created exclusively ("x": it fails if anything is there, a link included, and never follows
            // one), after removing a stale temporary of ours (a regular file, checked before the run).
            std::filesystem::remove(tileops_tmp, ec);
            if (!ec) {
                serialize::WriteOptions opt;
                opt.include_values = true;
                const std::string text = serialize::to_string(*trace, opt);
                std::FILE* f = std::fopen(tileops_tmp.c_str(), "wbx");
                if (!f) {
                    ec = std::error_code(errno, std::generic_category());
                } else {
                    const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
                    const bool closed = std::fclose(f) == 0;   // a failure flushing the last bytes is the write's too
                    if (!wrote || !closed) ec = std::make_error_code(std::errc::io_error);
                }
            }
            if (!ec) std::filesystem::rename(tileops_tmp, tileops_file, ec);
            if (ec) {
                std::error_code ignored;
                std::filesystem::remove(tileops_tmp, ignored);
                return fail("cannot write " + tileops_file + ": " + ec.message(), 2);
            }
            tileops_artifact = "trace.tileops";
        } else {
            std::filesystem::remove(tileops_file, ec);
            if (ec) return fail("cannot remove the earlier run's " + tileops_file + ": " + ec.message(), 2);
        }
    }
    // L-CA, the mesh machine. A program it does not model yet is not run, and says why (decided 2026-12-05); any
    // other failure is the run's.
    sw::kpu::cycle::MachineRun mr;
    std::string lca_not_run;
    if (!runs(ExecutionLevel::CycleAccurate)) lca_not_run = not_selected;
    else try {
        lca_started = true;
        sw::kpu::cycle::MachineRunOptions o;
        o.producer = std::string("kpu-run ") + std::string(sw::kpu::VERSION_FULL);
        o.bin_ps = bin_ps;
        o.aflow = aflow;
        mr = sw::kpu::cycle::run_machine(p, *spec, 0, inputs, o);
    } catch (const sw::kpu::cycle::DistributedUnsupported& e) {
        lca_not_run = e.what();
    } catch (const std::exception& e) {
        return fail("csp 2 " + p.name + ": " + e.what(), 1);
    }
    std::ostringstream summary;
    const auto& r = mr.run;
    summary << "csp 2 " << p.name << " on " << device.name
            << " (" << p.node_count() << " nodes, " << p.processes.size() << " processes, " << p.actions.size()
            << " actions; inputs " << inputs_note << ")\n";
    // What the array's schedule asks of the L2, beside what the deck's L2 gives it (#918): from the deck alone, so a
    // read or fill bound is named whether or not L-CA ran.
    if (device.cluster) {
        try {
            const sw::kpu::cycle::DmmOptions clocks;
            summary << sw::kpu::cycle::schedule_rates(device, clocks.kpu_ghz, clocks.l2_ghz).describe();
        } catch (const std::exception& e) {
            summary << "  schedule rates: not derived: " << e.what() << "\n";
        }
    }
    if (!lca_not_run.empty()) {
        summary << "  L-CA  not run: " << lca_not_run << "\n";
    } else {
        if (mr.records.recorded)
            summary << "  L-CA  " << (r.finished ? "" : "did not finish: stopped at ") << std::fixed << std::setprecision(3)
                    << r.time / 1000.0 << " ns, " << r.kpu_cycles << " kpu cycles, " << mr.records.dflow.events.size()
                    << " transactions, " << mr.records.dflow.steps.size() << " steps, XUE bins of " << mr.records.xue.bin_ps
                    << " ps\n";
        if (r.ok) {
            summary << "  every tile the machine left in L3, L2 and DRAM matches L-B's\n";
            // The lanes a stream holds to the end (#962): read through the harness's backdoor, not a machine path.
            if (!r.backdoor.empty())
                summary << "  the " << r.backdoor.size() / 2 << " L1 lane(s) a stream holds to the end match L-B's, read "
                        << "through the harness's backdoor\n";
        } else {
            summary << "  FAILED: " << r.failure << "\n";
            for (std::size_t i = 1; i < r.mismatches.size() && i < 20; ++i) summary << "          " << r.mismatches[i] << "\n";
        }
    }
    if (!replay_bad.empty())
        summary << "  FAILED: L-B's trace check: " << replay_bad << "\n";
    else if (trace)
        summary << "  L-B's tile-op trace (" << trace->ops().size() << " ops) replays to L-B's values\n";
    else
        summary << "  L-B's tile-op trace is not made: " << trace_note << "\n";
    if (mr.records.recorded && !mr.records.lb_recorded)
        summary << "  L-B's record (lb.dflow) is not written: " << mr.records.lb_error << "\n";
    // The operational laws on the machine's counters (M3c), as the memory, compute and system runs check theirs.
    const auto& laws = mr.records.law_errors;
    if (mr.records.recorded) {
        if (laws.empty())
            summary << "  the operational laws hold on all " << mr.records.rows.size() << " components and links\n";
        else {
            summary << "  LAWS: " << laws.size() << " violated\n";
            for (std::size_t i = 0; i < laws.size() && i < 20; ++i) summary << "          " << laws[i] << "\n";
        }
    }
    // Each DMA engine's memory-flow record (M3c): one an engine, as its LPDDR5 channel is.
    for (std::size_t e = 0; e < mr.records.mflow.size(); ++e)
        if (!mr.records.mflow[e].record)
            summary << "  DMA engine " << e << "'s memory-flow record (" << sw::kpu::cycle::mflow_artifact(e).second
                    << ") is not written: " << mr.records.mflow[e].error << "\n";
    // The PE-array dataflow record (#836): what it holds, and what it does not.
    if (aflow && !mr.records.recorded) summary << "  aflow: not recorded: L-CA did not run\n";
    if (aflow && mr.records.recorded) {
        for (const std::string& n : mr.records.aflow_notes) summary << "  aflow: " << n << ", not recorded\n";
        if (mr.records.aflow) {
            const auto& m = mr.records.aflow->manifest;
            summary << "  aflow: " << m["nodes"].size() << " node" << (m["nodes"].size() == 1 ? "" : "s") << ", "
                    << std::fixed << std::setprecision(1) << mr.records.aflow->bytes() / 1e6 << " MB";
            if (!m["truncated_at"].is_null()) {
                summary << ", TRUNCATED at clock " << m["truncated_at"].get<std::uint64_t>() << " (";
                if (m.contains("incomplete")) summary << m["incomplete"].get<std::string>();
                else summary << "its cap, " << aflow->cap_bytes / (1u << 20) << " MB";
                summary << ")";
            }
            summary << "\n";
        }
    }
    summary << lt1_line << lt2_line;
    std::cout << summary.str();
    if (row) {   // the sweep's cells: L-CA's number, or why it has none (L-T1's and L-T2's: lt_cells, above)
        lt_cells();
        if (!lca_not_run.empty()) row->lca = "not run";
        else if (!r.ok || !laws.empty()) row->lca = "FAILED";
        else row->lca = std::to_string(r.kpu_cycles);
    }
    if (do_step) print_steps(stepper.get(), step_note, step_level, step_limit);
    const bool lca_good = !lca_not_run.empty() || (r.ok && laws.empty());
    const bool good = lca_good && replay_bad.empty() && lt1_bad.empty() && lt2_bad.empty();
    const int code = good ? 0 : 1;
    // The trace outputs (--emit-tileops, --emit-tileops-kernel, --emit-tileops-result), written only after every level
    // that ran agreed: L-B's trace, once its replay reproduced L-B, and L-B's values.
    if (!emit_result.empty() || !emit_trace.empty() || !emit_kernel.empty()) {
        if (!good) {
            std::cout << "  the trace outputs are not written: they are written only when every level that ran agrees\n";
        } else {
            try {
                const auto write = [&](const std::string& file, const TileProgram& t, bool values, const std::string& what) {
                    if (file.empty()) return;
                    std::ofstream out(file, std::ios::binary);
                    serialize::WriteOptions opt;
                    opt.include_values = values;
                    out << serialize::to_string(t, opt);
                    out.close();   // a failure flushing the last bytes is the write's failure too (local review of M3d-2a)
                    if (!out) throw std::runtime_error("cannot write '" + file + "'");
                    std::cout << "wrote  " << file << "  (" << what << ")\n";
                };
                if (!emit_result.empty() && !lb_result) throw std::runtime_error("--emit-tileops-result: L-B did not run: " + trace_note);
                if ((!emit_trace.empty() || !emit_kernel.empty()) && !trace)
                    throw std::runtime_error("--emit-tileops: the program has no tile-op trace (" + trace_note + ")");
                if (lb_result) write(emit_result, *lb_result, true, "every operand, as the program leaves them");
                if (trace) {
                    write(emit_trace, *trace, true, "the program's tile-op trace, " + std::to_string(trace->ops().size()) + " ops, inputs inline");
                    write(emit_kernel, *trace, false, "the program's tile-op trace, " + std::to_string(trace->ops().size()) + " ops, structure only");
                }
            } catch (const std::exception& e) {
                return fail(std::string("the trace outputs: ") + e.what(), 2);
            }
        }
    }
    if (manifest) {
        try {
            nlohmann::json arts = {{"summary", "summary.txt"}};
            if (!tileops_artifact.empty()) arts["tileops"] = tileops_artifact;   // written before L-CA ran (above)
            if (mr.records.recorded) {
                for (const auto& [k, v] : sw::kpu::cycle::write_machine_records(mr.records, run_dir)) arts[k] = v;
            } else {   // no machine records: none of an earlier run's is left beside this run's (CodeRabbit on #842; #872)
                sw::kpu::cycle::remove_machine_records(run_dir, device.dma.engines);
            }
            // The L-T1 record is the tile-flow view's, beside the machine's: a failure to write it is noted, and the
            // run keeps its machine artifacts and its result (as lb.dflow's failure is; local review of M3b-2).
            std::string note;
            write_tflow_records(arts, note);
            if (!note.empty()) {
                std::cout << note;
                summary << note;
            }
            std::ofstream out(run_dir + "/summary.txt");
            out << summary.str();
            out.close();
            if (!out) throw std::runtime_error("cannot write " + run_dir + "/summary.txt");
            manifest->j["artifacts"] = arts;
        } catch (const std::exception& e) {
            return fail(e.what(), 2);
        }
        // As the other runs state theirs (check_run_dir.py): finished, and the tiles unlike L-B's. A run whose L-CA
        // did not run states why (lca_not_run), and has no machine records.
        manifest->j["result"] = {{"finished", lca_not_run.empty() ? r.finished : false}, {"end_ps", r.time},
                                 {"kpu_cycles", r.kpu_cycles}, {"data_errors", r.mismatches.size()},
                                 {"failure", r.failure}, {"law_errors", laws.size()},
                                 {"replay_errors", replay_bad.empty() ? 0 : 1}};
        if (!lca_not_run.empty()) manifest->j["result"]["lca_not_run"] = lca_not_run;
        // Each DMA engine's own counts, under its memory-flow record's artifact key (#799): mflow_check's M8 holds the
        // record to them, and to the engine's and its channel's counter rows (dma<e>, dma<e>.lpddr5). Its waits by the
        // record's names for them (the two enums are one order).
        static_assert(sw::kpu::cycle::kDmaWaits == record::MemoryFlowRecord::kWaitReasons);
        for (std::size_t e = 0; e < mr.records.mflow.size(); ++e) {
            const auto& f = mr.records.mflow[e];
            if (!f.record) continue;   // no record written, so nothing for M8 to hold to them
            nlohmann::json waits = nlohmann::json::object();
            for (std::size_t w = 0; w < sw::kpu::cycle::kDmaWaits; ++w)
                waits[record::to_string(static_cast<record::MemoryFlowRecord::WaitReason>(w))] = f.counts.waits[w];
            const auto& c = f.counts;
            const auto& d = f.dram;
            manifest->j["result"][sw::kpu::cycle::mflow_artifact(e).first] = {
                {"engine", e},
                {"dma", {{"loads", c.loads}, {"stores", c.stores}, {"fills", c.fills}, {"read_bursts", c.read_bursts},
                         {"write_bursts", c.write_bursts}, {"waits", waits}}},
                {"dram", {{"reads", d.reads}, {"writes", d.writes}, {"page_hits", d.page_hits}, {"page_empty", d.page_empty},
                          {"page_conflicts", d.page_conflicts}, {"refreshes", d.refreshes}}}};
        }
        if (!manifest->finish(good ? "ok" : "failed", code)) return 2;
        std::cout << "  run directory: " << run_dir << " (open it with tools/debug-server)\n";
    }
    return code;
}

// A sweep (#782): one csp 2 program on several deployments, each run as a run of its own (every level, every check
// against L-B), then a table of what each level gave on each. With --run-dir D, each deployment's run is D/<its file's
// stem>, so the debug server lists them side by side; the table is D/sweep.txt too. The sweep's exit code is its
// worst run's. What names one output for the run (the trace outputs, --step) is refused: each run would overwrite it.
int run_dcsp_sweep(const std::vector<std::string>& a, const std::string& path, const std::vector<std::string>& deploys) {
    for (const char* k : {"--emit-tileops", "--emit-tileops-kernel", "--emit-tileops-result", "--step", "--step-limit"})
        if (sw::kpu::program::driver::arg_present(a, k)) {
            std::cerr << "kpu-run: " << k << " names one output, and a sweep (--deploy given " << deploys.size()
                      << " times) runs the program once a deployment: run it on one deployment for that\n";
            return 2;
        }
    std::string err, run_dir;
    if (!arg_required(a, "--run-dir", run_dir, err)) {
        std::cerr << "kpu-run: " << err << "\n";
        return 2;
    }
    // Each run's directory: its deployment file's stem, distinct, so no run writes over another's.
    std::vector<std::string> dirs;
    for (const std::string& d : deploys) {
        const std::string stem = std::filesystem::path(d).stem().string();
        if (stem.empty() || stem == "." || stem == "..") {
            std::cerr << "kpu-run: --deploy " << d << ": a sweep names each run's directory after its deployment file\n";
            return 2;
        }
        if (stem == "sweep.txt") {   // the table's own name, in the same directory
            std::cerr << "kpu-run: --deploy " << d << ": its run directory would be the sweep's table, sweep.txt; rename "
                         "the deployment file\n";
            return 2;
        }
        if (std::find(dirs.begin(), dirs.end(), stem) != dirs.end()) {
            std::cerr << "kpu-run: --deploy names two deployments called " << stem << "; a sweep runs each deployment once, "
                         "in a run directory named after it\n";
            return 2;
        }
        dirs.push_back(stem);
    }
    // With a run directory: no two runs in one directory through a link, and the table's file a regular file or absent,
    // so writing it follows no link onto another file (both checked before any run).
    if (!run_dir.empty()) {
        std::vector<std::string> seen;
        for (std::size_t i = 0; i < dirs.size(); ++i) {
            const std::string at = resolved_path(run_dir + "/" + dirs[i]);
            for (std::size_t j = 0; j < seen.size(); ++j)
                if (seen[j] == at) {
                    std::cerr << "kpu-run: the sweep's run directories " << dirs[j] << " and " << dirs[i] << " are one directory ("
                              << at << "); each deployment's run takes its own\n";
                    return 2;
                }
            seen.push_back(at);
        }
        // Nor a link anywhere in a run directory an earlier run left, symbolic or hard: one run's file linked into
        // another's, or to the table, would have one run write over the other's (CodeRabbit on #933). A run writes no
        // links of its own, and each of its files has one name.
        for (const std::string& d : dirs) {
            namespace fs = std::filesystem;
            std::error_code lec;
            const fs::path top = run_dir + "/" + d;
            const auto top_st = fs::symlink_status(top, lec);
            if (fs::is_symlink(top_st)) {   // a run directory that is a link: what it names was never checked (CodeRabbit)
                std::cerr << "kpu-run: the sweep's run directory " << d << " is a link, " << top.string()
                          << "; a sweep's runs write only their own directories. Remove it, or use another --run-dir\n";
                return 2;
            }
            if (!fs::is_directory(top_st)) continue;   // absent: the run makes it
            for (fs::recursive_directory_iterator it(top, fs::directory_options::none, lec), end; !lec && it != end;
                 it.increment(lec))
                if (it->is_symlink(lec) || (it->is_regular_file(lec) && it->hard_link_count(lec) > 1)) {
                    std::cerr << "kpu-run: the sweep's run directory " << d << " holds a link, " << it->path().string()
                              << "; a sweep's runs write only their own files. Remove it, or use another --run-dir\n";
                    return 2;
                }
        }
        // Nor is the table one of the sweep's inputs: the program, a deployment or --inputs at D/sweep.txt would be
        // overwritten by the table after the runs read it (CodeRabbit on #933).
        {
            const std::string table = resolved_path(run_dir + "/sweep.txt");
            std::vector<std::string> ins = {path};
            ins.insert(ins.end(), deploys.begin(), deploys.end());
            for (std::size_t i = 0; i + 1 < a.size(); ++i)
                if (a[i] == "--inputs") ins.push_back(a[i + 1]);
            for (const std::string& in : ins) {
                const std::string at = resolved_path(in);
                if (at == table) {
                    std::cerr << "kpu-run: " << in << " is the sweep's table, " << run_dir
                              << "/sweep.txt; the sweep would write over it. Move it, or use another --run-dir\n";
                    return 2;
                }
                // Nor inside a run's directory, where the run writes its summary and records: a later run would read
                // what an earlier one wrote over it (CodeRabbit on #933).
                // Compared component by component: a string prefix depends on the separator (Windows writes '\\').
                const auto inside = [](const std::filesystem::path& p, const std::filesystem::path& dir) {
                    auto pi = p.begin();
                    for (auto di = dir.begin(); di != dir.end(); ++di, ++pi) {
                        if (di->empty()) continue;   // a trailing separator
                        if (pi == p.end() || *pi != *di) return false;
                    }
                    return pi != p.end();
                };
                for (const std::string& d : dirs) {
                    if (inside(std::filesystem::path(at), std::filesystem::path(resolved_path(run_dir + "/" + d)))) {
                        std::cerr << "kpu-run: " << in << " is inside the sweep's run directory " << d
                                  << ", which its run writes; a later run would read what it wrote. Move it, or use "
                                     "another --run-dir\n";
                        return 2;
                    }
                }
            }
        }
        std::error_code ec;
        const auto st = std::filesystem::symlink_status(run_dir + "/sweep.txt", ec);
        if (std::filesystem::exists(st) &&
            (!std::filesystem::is_regular_file(st) || std::filesystem::hard_link_count(run_dir + "/sweep.txt", ec) > 1)) {
            std::cerr << "kpu-run: the run directory's sweep.txt is not a regular file of its own (a link, or a file of "
                         "more than one name); the sweep writes its table there. Move it, or use another --run-dir\n";
            return 2;
        }
    }
    // The run's own options, without the deployments and the run directory, which each run takes its own of.
    std::vector<std::string> common;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] == "--deploy" || a[i] == "--run-dir") {
            ++i;
            continue;
        }
        common.push_back(a[i]);
    }
    std::vector<SweepRow> rows;
    std::vector<int> codes;
    for (std::size_t i = 0; i < deploys.size(); ++i) {
        std::vector<std::string> one = common;
        one.insert(one.end(), {"--deploy", deploys[i]});
        if (!run_dir.empty()) one.insert(one.end(), {"--run-dir", run_dir + "/" + dirs[i]});
        std::cout << "== " << deploys[i] << " (" << (i + 1) << " of " << deploys.size() << ")\n";
        SweepRow row;
        row.deploy = dirs[i];
        const int code = run_dcsp_program(one, path, &row);
        // A run that stopped before a level (a refusal of its deployment, say) ran none of what is left.
        for (std::string* c : {&row.lt1, &row.lt2, &row.lca})
            if (*c == "-") *c = code == 0 ? "not run" : "not run (exit " + std::to_string(code) + ")";
        std::cout.flush();
        rows.push_back(row);
        codes.push_back(code);
    }
    // The table: L-T1's and L-T2's makespans (uncalibrated cycles), L-CA's kpu cycles, and each run's exit code.
    std::ostringstream t;
    t << "sweep: " << path << " on " << deploys.size() << " deployments\n";
    const std::vector<std::string> head = {"deployment", "device", "L-T1", "L-T2", "L-CA", "exit"};
    std::vector<std::vector<std::string>> cells = {head};
    for (std::size_t i = 0; i < rows.size(); ++i)
        cells.push_back({rows[i].deploy, rows[i].device.empty() ? "-" : rows[i].device, rows[i].lt1, rows[i].lt2, rows[i].lca,
                         std::to_string(codes[i])});
    std::vector<std::size_t> w(head.size(), 0);
    for (const auto& c : cells)
        for (std::size_t j = 0; j < c.size(); ++j) w[j] = std::max(w[j], c[j].size());
    for (const auto& c : cells) {
        t << " ";
        for (std::size_t j = 0; j < c.size(); ++j)
            t << " " << (j < 2 ? std::left : std::right) << std::setw(static_cast<int>(w[j])) << c[j];
        t << "\n";
    }
    t << "  L-T1 and L-T2: makespans in cycles (uncalibrated); L-CA: kpu cycles; FAILED: the run's summary above says why\n";
    std::cout << t.str();
    const int worst = *std::max_element(codes.begin(), codes.end());
    if (!run_dir.empty()) {
        std::error_code mec;   // every run may have stopped before making its directory, so D may not exist yet
        std::filesystem::create_directories(run_dir, mec);
        std::ofstream out(run_dir + "/sweep.txt");
        out << t.str();
        out.close();
        if (!out) {
            std::cerr << "kpu-run: cannot write " << run_dir << "/sweep.txt\n";
            return std::max(worst, 2);
        }
        std::cout << "  sweep table: " << run_dir << "/sweep.txt\n";
    }
    return worst;
}

} // namespace

// The flags that wrote an L0 trace, before it was the tile-op trace (#837). They were read as their new names for a
// compatibility window; now they are refused, by name, with the name to use. A value never starts with '-'
// (arg_required), so a token here is always a flag. True when one was given.
bool removed_flag(const std::vector<std::string>& a) {
    static const std::map<std::string, std::string> kRenamed = {{"--emit-l0", "--emit-tileops"},
                                                                {"--emit-l0-kernel", "--emit-tileops-kernel"},
                                                                {"--emit-l0-result", "--emit-tileops-result"}};
    for (const std::string& s : a) {
        const auto it = kRenamed.find(s);
        if (it == kRenamed.end()) continue;
        std::cerr << "kpu-run: " << it->first << " is gone (renamed in #837): use " << it->second
                  << "\n";
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    const std::vector<std::string> a(argv + 1, argv + argc);
    if (removed_flag(a)) return 2;
    if (has_flag(a, "--help") || has_flag(a, "-h")) { usage(); return 0; }

    // kpu-run is the simulator: it runs a program, and does not write one
    // (kpu-run-csp-programs step 5). The derivation flags are refused by name, with where
    // their job went.
    for (const char* k : {"--algo", "--size", "--tile", "--act"})
        if (arg_present(a, k)) {
            std::cerr << "kpu-run: " << k << " left kpu-run (kpu-run-csp-programs step 5): kpu-run runs a "
                         "program and does not write one. Write it with kpu-csp-gen, then run it:\n"
                         "  kpu-csp-gen --algo matmul --size 64 --tile 16 --l3 16 -o matmul.csp\n"
                         "  kpu-run --program matmul.csp\n";
            return 2;
        }
    std::string err, program_path;
    if (!arg_required(a, "--program", program_path, err)) {
        std::cerr << "kpu-run: " << err << "\n";
        return 2;
    }
    if (program_path.empty()) {
        std::cerr << "kpu-run: --program is required: a CSP program (file.csp; write one with "
                     "kpu-csp-gen), or a tile-op trace (file.tileops), which runs at L-B as the oracle\n";
        return 2;
    }
    if (is_dcsp(program_path) || ends_with(program_path, ".csp")) {
        // A CSP program is csp 2, the one program format. What only the flat machine's path did is refused, with where
        // its job went (M3d-2b-2), and so is a flat (csp 1.x) program (M5-3b).
        static const std::map<std::string, std::string> kRetired = {
            {"--window", "it sized CTE's L-CA, which retired: the mesh machine is L-CA"},
            {"--trace-limit", "it capped CTE's L-CA trace, which retired"},
            {"--no-compare", "a run always checks every level against L-B"},
            {"--tflow", "the tile-flow record is tflow/ in --run-dir (version 7)"},
            {"--dflow", "the domain-flow records are dflow/ and lb.dflow/ in --run-dir (version 7)"},
            {"--dflow-limit", "--run-dir writes dflow/ and lb.dflow/ (version 7); the v6 options retired"},
            {"--dflow-values", "the v6 options retired: --run-dir writes lb.dflow/ with every tile's values when the mesh machine runs the program and the record carries its types"},
            {"--dflow-values-cap", "the v6 options retired: --run-dir writes lb.dflow/ with every tile's values when the mesh machine runs the program and the record carries its types"},
            {"--dflow-lt1", "L-T1's own timed .dflow retired; --run-dir writes L-T1's tile-flow record, tflow/, when L-T1 can time the program"},
            {"--dflow-lca", "--run-dir writes the mesh machine's dflow/ (version 7); the v6 options retired"},
            {"--timeline", "the L-T1 legs as a Chrome trace on csp 2 is #791 (v0.11.0); the tile-flow view (tflow/) shows them"},
            {"--bubbles", "the reuse and bubble report on csp 2 is #792 (v0.11.0)"},
            {"--tile-commands", "the RTL tile-command lowering moved out of v0.10.0 (D4, #397)"},
            {"--memory-subsystem", "the mesh machine's run (--run-dir) writes each DMA engine's mem.mflow and counters.json (M3c)"},
            {"--memory-trace", "the memory-subsystem mode retired: --run-dir writes the mesh machine's records (M3c)"},
            {"--memory-counters", "the memory-subsystem mode retired: --run-dir writes counters.json (M3c)"},
            {"--memory-mflow", "the memory-subsystem mode retired: --run-dir writes each DMA engine's mem.mflow (M3c)"},
            {"--compute-subsystem", "the mesh machine's run (--run-dir) records the compute tiles, in xue/ and dflow/"},
            {"--compute-trace", "the compute-subsystem mode retired: --run-dir writes the mesh machine's records"},
            {"--compute-counters", "the compute-subsystem mode retired: --run-dir writes counters.json (M3c)"},
            {"--compute-heatmap", "the compute-subsystem mode retired: --run-dir writes the mesh machine's records"},
            {"--system", "the mesh machine's run (--run-dir) is the joined machine"},
            {"--system-trace", "the system mode retired: --run-dir writes the mesh machine's records"},
            {"--system-counters", "the system mode retired: --run-dir writes counters.json (M3c)"},
        };
        for (const std::string& t : a) {
            if (const auto r = kRetired.find(t); r != kRetired.end()) {
                std::cerr << "kpu-run: " << t << " retired with the flat machine's path (the one-format migration, M3d): "
                          << r->second << "\n";
                return 2;
            }
        }
        if (!is_dcsp(program_path)) {
            std::ifstream fin(program_path);
            if (!fin) {
                std::cerr << "kpu-run: cannot read " << program_path << "\n";
                return 2;
            }
            std::stringstream ftext;
            ftext << fin.rdbuf();
            const bool flat = ftext.str().find("csp 1.") != std::string::npos;
            std::cerr << "kpu-run: " << program_path
                      << (flat ? " is a csp 1.x program, and the flat format retired (the one-format migration, M5-3b): "
                                 "kpu-run reads csp 2, the one program format. The flat programs the migration carried "
                                 "are csp 2 in tests/program/csp2/, and kpu-csp-gen --distributed writes csp 2\n"
                               : " is not a csp 2 program: its text starts with the header `csp 2`\n");
            return 2;
        }
        return run_dcsp_program(a, program_path);
    }
    return run_tileops_program(a, program_path);
}
