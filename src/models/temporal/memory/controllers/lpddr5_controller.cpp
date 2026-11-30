// ============================================================================
// src/components/memory/lpddr5_memory_controller.cpp
// LPDDR5 Memory Controller implementation with formal invariant checking
// ============================================================================

#include <stdexcept>
#include <sw/kpu/models/temporal/memory/controllers/lpddr5_controller.hpp>
#include <sw/trace/trace_entry.hpp>
#include <sw/trace/resource_tracker.hpp>
#include <algorithm>
#include <cstring>
#include <sstream>
#include <cassert>

namespace sw::kpu::lpddr5 {

// Note: We use fully qualified lpddr5::BankState:: to avoid ambiguity with
// IMemoryController::BankState which is brought in through inheritance.

// ============================================================================
// Constructor
// ============================================================================

LPDDR5MemoryController::LPDDR5MemoryController(const Config& config)
    : lpddr5_config_(config)
{
    if (config.write_batching && (config.write_batch < 4 || config.write_batch > 8 || config.read_idle_clocks > 15))
        throw std::invalid_argument("LPDDR5MemoryController: write batching takes a batch of 4 to 8 writes and 0 to 15 idle "
                                    "read clocks, not " + std::to_string(config.write_batch) + " and " +
                                    std::to_string(config.read_idle_clocks));
    // Initialize bank groups for each bank
    // Use explicit bounds to avoid GCC false positive -Wstringop-overflow
    const uint8_t num_ch = std::min<uint8_t>(lpddr5_config_.num_channels, 2);
    for (uint8_t ch = 0; ch < num_ch; ++ch) {
        for (uint8_t b = 0; b < 16; ++b) {
            channels_[ch].banks[b].bank_group = b / 4;
        }
    }

    // Initialize interface config from LPDDR5 config
    interface_config_.fidelity = sw::kpu::SimulationFidelity::CYCLE_ACCURATE;
    interface_config_.technology = sw::kpu::MemoryTechnology::LPDDR5;
    interface_config_.verification = sw::kpu::VerificationLevel::INVARIANTS;
    interface_config_.num_channels = config.num_channels;
    interface_config_.banks_per_channel = config.banks_per_channel;
    interface_config_.bank_groups = config.bank_groups;
    interface_config_.queue_depth = config.queue_depth;
    interface_config_.row_bits = config.row_bits;
    interface_config_.col_bits = config.col_bits;
    interface_config_.bank_bits = config.bank_bits;
    interface_config_.channel_bits = config.channel_bits;
}

LPDDR5MemoryController::LPDDR5MemoryController(const sw::kpu::MemoryControllerConfig& config)
    : LPDDR5MemoryController(Config{})  // Start with defaults
{
    // Copy relevant fields from interface config
    lpddr5_config_.num_channels = config.num_channels;
    lpddr5_config_.banks_per_channel = config.banks_per_channel;
    lpddr5_config_.bank_groups = config.bank_groups;
    lpddr5_config_.queue_depth = config.queue_depth;
    lpddr5_config_.row_bits = config.row_bits;
    lpddr5_config_.col_bits = config.col_bits;
    lpddr5_config_.bank_bits = config.bank_bits;
    lpddr5_config_.channel_bits = config.channel_bits;

    // Copy timing parameters
    lpddr5_config_.timing.tRCD = config.timing.tRCD;
    lpddr5_config_.timing.tRP = config.timing.tRP;
    lpddr5_config_.timing.tRAS = config.timing.tRAS;
    lpddr5_config_.timing.tRC = config.timing.tRC;
    lpddr5_config_.timing.tCL = config.timing.tCL;
    lpddr5_config_.timing.tWL = config.timing.tWL;
    lpddr5_config_.timing.tWR = config.timing.tWR;
    lpddr5_config_.timing.tRTP = config.timing.tRTP;
    lpddr5_config_.timing.tRRD_L = config.timing.tRRD_L;
    lpddr5_config_.timing.tRRD_S = config.timing.tRRD_S;
    lpddr5_config_.timing.tCCD_L = config.timing.tCCD_L;
    lpddr5_config_.timing.tCCD_S = config.timing.tCCD_S;
    lpddr5_config_.timing.tWTR_L = config.timing.tWTR_L;
    lpddr5_config_.timing.tWTR_S = config.timing.tWTR_S;
    lpddr5_config_.timing.tRTW = config.timing.tRTW;
    lpddr5_config_.timing.tFAW = config.timing.tFAW;

    // Store interface config
    interface_config_ = config;
    interface_config_.fidelity = sw::kpu::SimulationFidelity::CYCLE_ACCURATE;
    interface_config_.technology = sw::kpu::MemoryTechnology::LPDDR5;

    // Set verification level based on config
    check_invariants_ = (config.verification == sw::kpu::VerificationLevel::INVARIANTS ||
                        config.verification == sw::kpu::VerificationLevel::PROTOCOL);
    tracing_enabled_ = config.enable_tracing;

    // Reinitialize bank groups
    for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
        for (uint8_t b = 0; b < 16; ++b) {
            channels_[ch].banks[b].bank_group = b / 4;
        }
    }
}

// ============================================================================
// Request submission
// ============================================================================

std::optional<uint64_t> LPDDR5MemoryController::submit_read(
    uint64_t address, uint32_t size, std::function<void()> callback)
{
    if (!can_accept()) {
        return std::nullopt;
    }

    MemoryRequest req;
    req.id = next_request_id_++;
    req.type = RequestType::READ;
    req.address = address;
    req.size = size;
    req.submit_cycle = current_cycle_;
    req.callback = std::move(callback);
    req.data.resize(size);

    decode_address(address, req.channel, req.bank, req.row, req.col);

    pending_queue_.push_back(std::move(req));
    stats_.reads++;

    return req.id;
}

std::optional<uint64_t> LPDDR5MemoryController::submit_write(
    uint64_t address, const void* data, uint32_t size, std::function<void()> callback)
{
    if (!can_accept()) {
        return std::nullopt;
    }

    MemoryRequest req;
    req.id = next_request_id_++;
    req.type = RequestType::WRITE;
    req.address = address;
    req.size = size;
    req.submit_cycle = current_cycle_;
    req.callback = std::move(callback);

    req.data.resize(size);
    if (data) {
        std::memcpy(req.data.data(), data, size);
    }

    decode_address(address, req.channel, req.bank, req.row, req.col);

    pending_queue_.push_back(std::move(req));
    stats_.writes++;

    return req.id;
}

// ============================================================================
// Simulation interface
// ============================================================================

void LPDDR5MemoryController::tick() {
    // Check invariants at start of cycle
    if (check_invariants_) {
        check_all_invariants();
    }

    // Update state machines
    update_bank_states();
    update_bus_states();

    // Handle refresh
    handle_refresh();

    // Schedule new requests
    schedule_requests();

    // Complete finished requests
    complete_requests();

    // Finalize bus traces - only trace IDLE if bus is still IDLE after scheduling
    // This avoids spurious BUSY->IDLE->BUSY transitions on the same cycle
    finalize_bus_traces();

    current_cycle_++;

    // Sync interface stats (lazily - only sync when accessed would be more efficient,
    // but syncing every tick ensures consistency)
    sync_interface_stats();
    if (check_invariants_ && !violations_.empty()) {
        sync_interface_violations();
    }
}

void LPDDR5MemoryController::drain() {
    const uint64_t MAX_DRAIN_CYCLES = 100000;
    uint64_t start = current_cycle_;

    while (has_pending() && (current_cycle_ - start) < MAX_DRAIN_CYCLES) {
        tick();
    }
}

void LPDDR5MemoryController::reset() {
    for (uint8_t ch = 0; ch < 2; ++ch) {
        channels_[ch] = Channel{};
        for (uint8_t b = 0; b < 16; ++b) {
            channels_[ch].banks[b].bank_group = b / 4;
        }
    }

    pending_queue_.clear();
    active_requests_.clear();

    current_cycle_ = 0;
    next_request_id_ = 1;
    stats_ = Statistics{};
    interface_stats_.reset();
    violations_.clear();
    interface_violations_.clear();
}

// ============================================================================
// State queries
// ============================================================================

bool LPDDR5MemoryController::has_pending() const {
    return !pending_queue_.empty() || !active_requests_.empty();
}

bool LPDDR5MemoryController::can_accept() const {
    return pending_queue_.size() < lpddr5_config_.queue_depth;
}

size_t LPDDR5MemoryController::pending_count() const {
    return pending_queue_.size() + active_requests_.size();
}

// Convert LPDDR5 BankState to IMemoryController::BankState
static sw::kpu::IMemoryController::BankState to_interface_state(lpddr5::BankState state) {
    switch (state) {
        case lpddr5::BankState::IDLE:        return sw::kpu::IMemoryController::BankState::IDLE;
        case lpddr5::BankState::ACTIVATING:  return sw::kpu::IMemoryController::BankState::ACTIVATING;
        case lpddr5::BankState::ACTIVE:      return sw::kpu::IMemoryController::BankState::ACTIVE;
        case lpddr5::BankState::READING:     return sw::kpu::IMemoryController::BankState::READING;
        case lpddr5::BankState::WRITING:     return sw::kpu::IMemoryController::BankState::WRITING;
        case lpddr5::BankState::PRECHARGING: return sw::kpu::IMemoryController::BankState::PRECHARGING;
        case lpddr5::BankState::REFRESHING:  return sw::kpu::IMemoryController::BankState::REFRESHING;
        default:                             return sw::kpu::IMemoryController::BankState::IDLE;
    }
}

sw::kpu::IMemoryController::BankState LPDDR5MemoryController::get_bank_state(
    uint8_t channel, uint8_t bank) const
{
    return to_interface_state(get_lpddr5_bank_state(channel, bank));
}

lpddr5::BankState LPDDR5MemoryController::get_lpddr5_bank_state(uint8_t channel, uint8_t bank) const {
    if (channel >= lpddr5_config_.num_channels || bank >= 16) {
        return lpddr5::BankState::IDLE;
    }
    return channels_[channel].banks[bank].state;
}

bool LPDDR5MemoryController::is_bank_idle(uint8_t channel, uint8_t bank) const {
    return get_lpddr5_bank_state(channel, bank) == lpddr5::BankState::IDLE;
}

bool LPDDR5MemoryController::is_row_open(uint8_t channel, uint8_t bank, uint32_t row) const {
    if (channel >= lpddr5_config_.num_channels || bank >= 16) {
        return false;
    }
    const Bank& b = channels_[channel].banks[bank];
    return (b.state == lpddr5::BankState::ACTIVE ||
            b.state == lpddr5::BankState::READING ||
            b.state == lpddr5::BankState::WRITING) &&
           b.open_row == row;
}

void LPDDR5MemoryController::reset_stats() {
    stats_ = Statistics{};
    interface_stats_.reset();
}

void LPDDR5MemoryController::sync_interface_stats() {
    interface_stats_.reads = stats_.reads;
    interface_stats_.writes = stats_.writes;
    interface_stats_.page_hits = stats_.page_hits;
    interface_stats_.page_empty = stats_.page_empty;
    interface_stats_.page_conflicts = stats_.page_conflicts;
    interface_stats_.total_latency = stats_.total_latency;
    interface_stats_.stall_cycles = stats_.stall_cycles;
    interface_stats_.refreshes = stats_.refreshes;
    interface_stats_.read_to_write_turnarounds = stats_.read_to_write_turnarounds;
    interface_stats_.write_to_read_turnarounds = stats_.write_to_read_turnarounds;

    // Compute overall min/max from read/write min/max
    interface_stats_.min_latency = std::min(stats_.read_latency_min, stats_.write_latency_min);
    interface_stats_.max_latency = std::max(stats_.read_latency_max, stats_.write_latency_max);
}

void LPDDR5MemoryController::sync_interface_violations() {
    interface_violations_.clear();
    for (const auto& v : violations_) {
        interface_violations_.push_back({
            v.cycle,
            v.invariant_id,
            v.message,
            v.channel,
            v.bank
        });
    }
}

// ============================================================================
// Address decoding
// ============================================================================

void LPDDR5MemoryController::decode_address(
    uint64_t address, uint8_t& channel, uint8_t& bank,
    uint32_t& row, uint32_t& col) const
{
    // Simple interleaved address mapping:
    // [row | bank | col | channel | byte_offset]
    uint32_t byte_offset_bits = 6;  // 64-byte cache line
    uint32_t col_bits = lpddr5_config_.col_bits;
    uint32_t bank_bits = lpddr5_config_.bank_bits;
    uint32_t channel_bits = (lpddr5_config_.num_channels > 1) ? 1 : 0;

    uint64_t addr = address >> byte_offset_bits;

    if (channel_bits > 0) {
        channel = static_cast<uint8_t>(addr & ((1 << channel_bits) - 1));
        addr >>= channel_bits;
    } else {
        channel = 0;
    }

    col = addr & ((1 << col_bits) - 1);
    addr >>= col_bits;

    bank = static_cast<uint8_t>(addr & ((1 << bank_bits) - 1));
    addr >>= bank_bits;

    row = addr & ((1 << lpddr5_config_.row_bits) - 1);
}

// ============================================================================
// Burst cycles
// ============================================================================

uint32_t LPDDR5MemoryController::burst_cycles() const {
    return (lpddr5_config_.burst_length == BurstLength::BL16) ?
           lpddr5_config_.timing.tBurst_BL16 : lpddr5_config_.timing.tBurst_BL32;
}

// ============================================================================
// tFAW tracking
// ============================================================================

bool LPDDR5MemoryController::check_tFAW(uint8_t channel) const {
    const auto& ch = channels_[channel];
    const auto& timing = lpddr5_config_.timing;

    // At most four activates in any tFAW window: a fifth may issue only when one of the last four
    // is tFAW old. An empty entry is kNever (an activate at cycle 0 is a real activate).
    int count = 0;
    for (int i = 0; i < 4; ++i)
        if (ch.activate_window[i] != lpddr5::kNever &&
            current_cycle_ - ch.activate_window[i] < timing.tFAW)
            ++count;
    return count < 4;
}

void LPDDR5MemoryController::record_activate(uint8_t channel) {
    auto& ch = channels_[channel];
    ch.activate_window[ch.activate_index] = current_cycle_;
    ch.activate_index = (ch.activate_index + 1) % 4;
}

// ============================================================================
// Bank operation checks
// ============================================================================

bool LPDDR5MemoryController::can_activate(uint8_t channel, uint8_t bank, uint64_t cycle) const {
    const auto& ch = channels_[channel];
    const Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    // INV-BANK-1: Bank must be IDLE
    if (b.state != lpddr5::BankState::IDLE) {
        return false;
    }

    // INV-BANK-3: tRP must have elapsed since last precharge
    if (cycle < b.state_until) {
        return false;
    }

    // tRC: time since last activate on same bank
    if (!elapsed(cycle, b.last_activate, timing.tRC)) {
        return false;
    }

    // Bank group timing
    uint8_t bg = bank / 4;
    const BankGroup& bank_group = ch.bank_groups[bg];

    // tRRD_L: same bank group
    if (!elapsed(cycle, bank_group.last_activate, timing.tRRD_L)) {
        return false;
    }

    // tRRD_S: any bank group (it was not checked at all)
    if (!elapsed(cycle, ch.last_activate_any, timing.tRRD_S)) {
        return false;
    }

    // Check tFAW
    if (!check_tFAW(channel)) {
        return false;
    }

    // Command bus available
    if (ch.cmd_bus_state != CommandBusState::IDLE) {
        return false;
    }

    return true;
}

bool LPDDR5MemoryController::can_read(uint8_t channel, uint8_t bank, uint64_t cycle) const {
    const auto& ch = channels_[channel];
    const Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    // INV-BANK-7: a row must be open. A CAS may follow another CAS to the same open row while
    // the earlier burst is still on the bus (READING/WRITING) -- that is what pipelines reads.
    if (b.state != lpddr5::BankState::ACTIVE && b.state != lpddr5::BankState::READING &&
        b.state != lpddr5::BankState::WRITING) {
        return false;
    }

    // INV-BANK-2: tRCD must have elapsed
    if (cycle < b.state_until) {
        return false;
    }

    // CAS-to-CAS: tCCD_L within a bank group, tCCD_S across them
    uint8_t bg = bank / 4;
    const BankGroup& bank_group = ch.bank_groups[bg];
    if (!elapsed(cycle, bank_group.last_cas, timing.tCCD_L) ||
        !elapsed(cycle, ch.last_cas_any, timing.tCCD_S)) {
        return false;
    }

    // Write-to-read turnaround: tWTR_L after a write in this bank group, tWTR_S otherwise
    if (ch.last_was_write) {
        const uint32_t twtr = (ch.last_write_bg == bg) ? timing.tWTR_L : timing.tWTR_S;
        if (cycle < ch.write_data_end + twtr) {
            return false;
        }
    }

    // Data bus: this burst occupies [cycle + tCL, cycle + tCL + burst). It may be issued as
    // soon as that window starts after the scheduled bursts end -- not after they finish.
    if (cycle + timing.tCL < ch.data_bus_until) {
        return false;
    }

    // Command bus available
    if (ch.cmd_bus_state != CommandBusState::IDLE) {
        return false;
    }

    return true;
}

bool LPDDR5MemoryController::can_write(uint8_t channel, uint8_t bank, uint64_t cycle) const {
    const auto& ch = channels_[channel];
    const Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    // INV-BANK-7: a row must be open (see can_read)
    if (b.state != lpddr5::BankState::ACTIVE && b.state != lpddr5::BankState::READING &&
        b.state != lpddr5::BankState::WRITING) {
        return false;
    }

    // INV-BANK-2: tRCD must have elapsed
    if (cycle < b.state_until) {
        return false;
    }

    // CAS-to-CAS: tCCD_L within a bank group, tCCD_S across them
    uint8_t bg = bank / 4;
    const BankGroup& bank_group = ch.bank_groups[bg];
    if (!elapsed(cycle, bank_group.last_cas, timing.tCCD_L) ||
        !elapsed(cycle, ch.last_cas_any, timing.tCCD_S)) {
        return false;
    }

    // Read-to-write turnaround (tRTW) after the last read's data
    if (!ch.last_was_write && ch.data_bus_until > 0) {
        if (cycle < ch.data_bus_until + timing.tRTW) {
            return false;
        }
    }

    // Data bus: this burst occupies [cycle + tWL, cycle + tWL + burst)
    if (cycle + timing.tWL < ch.data_bus_until) {
        return false;
    }

    // Command bus available
    if (ch.cmd_bus_state != CommandBusState::IDLE) {
        return false;
    }

    return true;
}

bool LPDDR5MemoryController::can_precharge(uint8_t channel, uint8_t bank, uint64_t cycle) const {
    const auto& ch = channels_[channel];
    const Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    // INV-BANK-8: Bank must be ACTIVE (not during burst)
    if (b.state != lpddr5::BankState::ACTIVE) {
        return false;
    }

    // INV-BANK-4: tRAS must have elapsed
    if (cycle < b.last_activate + timing.tRAS) {
        return false;
    }

    // INV-BANK-5: tWR must have elapsed after write
    if (b.last_write_cmd > 0) {
        uint64_t write_done = b.last_write_cmd + timing.tWL + burst_cycles();
        if (cycle < write_done + timing.tWR) {
            return false;
        }
    }

    // INV-BANK-6: tRTP must have elapsed after read
    if (b.last_read_cmd > 0) {
        if (cycle < b.last_read_cmd + timing.tRTP) {
            return false;
        }
    }

    // Command bus available (it was not checked: a refresh-driven and a scheduled command could
    // both issue in one cycle)
    if (ch.cmd_bus_state != CommandBusState::IDLE) {
        return false;
    }

    return true;
}

bool LPDDR5MemoryController::can_refresh(uint8_t channel, uint8_t bank) const {
    // INV-BANK-9: Bank must be IDLE, and the command bus free
    return channels_[channel].banks[bank].state == lpddr5::BankState::IDLE &&
           channels_[channel].cmd_bus_state == CommandBusState::IDLE;
}

bool LPDDR5MemoryController::refresh_due(uint8_t channel, uint8_t bank) const {
    if (refresh_mode_ == RefreshMode::DISABLED || !deadline_enforcement_) return false;
    // One interval before the 16 x tREFIpb deadline: enough to let the bank's last burst finish,
    // precharge it, and refresh it before the deadline passes.
    const Bank& b = channels_[channel].banks[bank];
    return current_cycle_ >= b.last_refresh + 15ull * lpddr5_config_.timing.tREFIpb;
}

bool LPDDR5MemoryController::open_row_hit_pending(uint8_t channel, uint8_t bank) const {
    const Bank& b = channels_[channel].banks[bank];
    for (const MemoryRequest& r : pending_queue_)
        if (r.channel == channel && r.bank == bank && r.row == b.open_row && (!serving_ || r.type == *serving_)) return true;
    return false;
}

bool LPDDR5MemoryController::older_open_row_hit_pending(uint8_t channel, uint8_t bank,
                                                        const MemoryRequest& than) const {
    const Bank& b = channels_[channel].banks[bank];
    for (const MemoryRequest& r : pending_queue_) {
        if (&r == &than) break;   // the queue is in arrival order: what follows is younger
        if (r.channel == channel && r.bank == bank && r.row == b.open_row && (!serving_ || r.type == *serving_)) return true;
    }
    return false;
}

// ============================================================================
// Bank operations
// ============================================================================

void LPDDR5MemoryController::do_activate(uint8_t channel, uint8_t bank, uint32_t row, uint64_t request_id) {
    auto& ch = channels_[channel];
    Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    b.state = lpddr5::BankState::ACTIVATING;
    b.open_row = row;
    b.state_until = current_cycle_ + timing.tRCD;
    b.last_activate = current_cycle_;

    // INV-002: Track which request opened this page for PRECHARGE tracing
    // When PRECHARGE is issued later, it will use this ID so the command
    // is associated with the transaction that triggered it.
    b.page_opener_request_id = request_id;

    // Update bank group, and the channel-wide history tRRD_S reads
    uint8_t bg = bank / 4;
    ch.bank_groups[bg].last_activate = current_cycle_;
    ch.last_activate_any = current_cycle_;

    // Record for tFAW
    record_activate(channel);

    // Command bus busy for 1 cycle
    ch.cmd_bus_state = CommandBusState::BUSY;
    ch.cmd_bus_until = current_cycle_ + 1;

    // Trace the operation - use the request_id so ACTIVATE is correlated with its CAS command
    trace_bank_state_change(channel, bank, lpddr5::BankState::ACTIVATING, "ACTIVATE row " + std::to_string(row));
    trace_command(channel, bank, "ACTIVATE", timing.tRCD, request_id);
    observe(CommandRecord::Kind::Activate, channel, bank, row, 0, timing.tRCD, 0, request_id,
            false, false);
    trace_bus_state_change(channel, false, "BUSY", "ACT cmd");
}

void LPDDR5MemoryController::do_read(uint8_t channel, uint8_t bank, MemoryRequest& req) {
    auto& ch = channels_[channel];
    Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    b.state = lpddr5::BankState::READING;
    b.last_read_cmd = current_cycle_;
    b.burst_end = current_cycle_ + timing.tCL + burst_cycles();

    // Update bank group, and the channel-wide history tCCD_S reads
    uint8_t bg = bank / 4;
    ch.bank_groups[bg].last_cas = current_cycle_;
    ch.last_cas_any = current_cycle_;

    // Track turnarounds (must check BEFORE updating last_was_write)
    if (ch.last_was_write) {
        stats_.write_to_read_turnarounds++;
    }

    // The burst occupies the data bus over [now + tCL, burst_end); can_read() only let this
    // CAS through if that window starts after every scheduled burst ends.
    ch.data_bus_state = DataBusState::READ_BURST;
    ch.data_bus_until = b.burst_end;
    ch.last_was_write = false;

    // Command bus busy for 1 cycle
    ch.cmd_bus_state = CommandBusState::BUSY;
    ch.cmd_bus_until = current_cycle_ + 1;

    // Set request completion time
    req.issue_cycle = current_cycle_;
    req.complete_cycle = b.burst_end;

    // Trace the operation
    uint64_t duration = timing.tCL + burst_cycles();
    trace_bank_state_change(channel, bank, lpddr5::BankState::READING, "READ burst");
    trace_command(channel, bank, "READ", duration, req.id);
    observe(CommandRecord::Kind::Read, channel, bank, req.row, req.col, duration,
            current_cycle_ + timing.tCL, req.id, req.triggered_activate, req.triggered_conflict);
    trace_bus_state_change(channel, true, "BUSY", "READ burst");
    trace_bus_state_change(channel, false, "BUSY", "RD cmd");
}

void LPDDR5MemoryController::do_write(uint8_t channel, uint8_t bank, MemoryRequest& req) {
    auto& ch = channels_[channel];
    Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    b.state = lpddr5::BankState::WRITING;
    b.last_write_cmd = current_cycle_;
    b.burst_end = current_cycle_ + timing.tWL + burst_cycles();

    // Update bank group
    uint8_t bg = bank / 4;
    ch.bank_groups[bg].last_cas = current_cycle_;
    ch.bank_groups[bg].last_write = current_cycle_;
    ch.last_cas_any = current_cycle_;
    ch.write_data_end = b.burst_end;
    ch.last_write_bg = bg;

    // Data bus busy after tWL
    ch.data_bus_state = DataBusState::WRITE_BURST;
    ch.data_bus_until = b.burst_end;

    // Track turnarounds
    if (!ch.last_was_write) {
        stats_.read_to_write_turnarounds++;
    }
    ch.last_was_write = true;

    // Command bus busy for 1 cycle
    ch.cmd_bus_state = CommandBusState::BUSY;
    ch.cmd_bus_until = current_cycle_ + 1;

    // Set request completion time
    req.issue_cycle = current_cycle_;
    req.complete_cycle = b.burst_end;

    // Trace the operation
    uint64_t duration = timing.tWL + burst_cycles();
    trace_bank_state_change(channel, bank, lpddr5::BankState::WRITING, "WRITE burst");
    trace_command(channel, bank, "WRITE", duration, req.id);
    observe(CommandRecord::Kind::Write, channel, bank, req.row, req.col, duration,
            current_cycle_ + timing.tWL, req.id, req.triggered_activate, req.triggered_conflict);
    trace_bus_state_change(channel, true, "BUSY", "WRITE burst");
    trace_bus_state_change(channel, false, "BUSY", "WR cmd");
}

void LPDDR5MemoryController::do_precharge(uint8_t channel, uint8_t bank) {
    auto& ch = channels_[channel];
    Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    // INV-002: Capture the request_id that opened this page before clearing it
    // This ensures PRECHARGE is traced with the same txn_id as the request
    // that triggered the page open, maintaining command-to-transaction association.
    uint64_t request_id = b.page_opener_request_id;

    b.state = lpddr5::BankState::PRECHARGING;
    b.state_until = current_cycle_ + timing.tRP;

    // Command bus busy for 1 cycle
    ch.cmd_bus_state = CommandBusState::BUSY;
    ch.cmd_bus_until = current_cycle_ + 1;

    // Trace the operation with the correct request_id (not 0)
    trace_bank_state_change(channel, bank, lpddr5::BankState::PRECHARGING, "PRECHARGE");
    trace_command(channel, bank, "PRECHARGE", timing.tRP, request_id);
    observe(CommandRecord::Kind::Precharge, channel, bank, b.open_row, 0, timing.tRP, 0, request_id,
            false, false);
    trace_bus_state_change(channel, false, "BUSY", "PRE cmd");
}

void LPDDR5MemoryController::do_refresh(uint8_t channel, uint8_t bank) {
    auto& ch = channels_[channel];
    Bank& b = ch.banks[bank];
    const auto& timing = lpddr5_config_.timing;

    b.state = lpddr5::BankState::REFRESHING;
    b.state_until = current_cycle_ + timing.tRFCpb;
    b.last_refresh = current_cycle_;

    stats_.refreshes++;

    // Command bus busy for 1 cycle
    ch.cmd_bus_state = CommandBusState::BUSY;
    ch.cmd_bus_until = current_cycle_ + 1;

    // Trace the operation
    trace_bank_state_change(channel, bank, lpddr5::BankState::REFRESHING, "REFRESH");
    trace_command(channel, bank, "REFRESH", timing.tRFCpb, 0);
    observe(CommandRecord::Kind::Refresh, channel, bank, 0, 0, timing.tRFCpb, 0, 0, false, false);
    trace_bus_state_change(channel, false, "BUSY", "REF cmd");
}

// ============================================================================
// State updates
// ============================================================================

void LPDDR5MemoryController::update_bank_states() {
    for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
        for (uint8_t b = 0; b < 16; ++b) {
            Bank& bank = channels_[ch].banks[b];

            if (current_cycle_ >= bank.state_until) {
                switch (bank.state) {
                    case lpddr5::BankState::ACTIVATING:
                        bank.state = lpddr5::BankState::ACTIVE;
                        trace_bank_state_change(ch, b, lpddr5::BankState::ACTIVE, "tRCD complete");
                        break;
                    case lpddr5::BankState::PRECHARGING:
                        bank.state = lpddr5::BankState::IDLE;
                        bank.open_row = 0;
                        bank.last_read_cmd = 0;
                        bank.last_write_cmd = 0;
                        trace_bank_state_change(ch, b, lpddr5::BankState::IDLE, "tRP complete");
                        break;
                    case lpddr5::BankState::REFRESHING:
                        bank.state = lpddr5::BankState::IDLE;
                        trace_bank_state_change(ch, b, lpddr5::BankState::IDLE, "tRFCpb complete");
                        break;
                    default:
                        break;
                }
            }

            // Burst completion
            if (current_cycle_ >= bank.burst_end) {
                if (bank.state == lpddr5::BankState::READING || bank.state == lpddr5::BankState::WRITING) {
                    bank.state = lpddr5::BankState::ACTIVE;
                    trace_bank_state_change(ch, b, lpddr5::BankState::ACTIVE, "burst complete");
                }
            }
        }
    }
}

void LPDDR5MemoryController::update_bus_states() {
    for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
        Channel& channel = channels_[ch];

        // Command bus
        if (current_cycle_ >= channel.cmd_bus_until &&
            channel.cmd_bus_state != CommandBusState::IDLE) {
            channel.cmd_bus_state = CommandBusState::IDLE;
            // Defer IDLE tracing until end of tick to avoid spurious transitions
            channel.deferred_cmd_bus_idle_trace = true;
        }

        // Data bus
        if (current_cycle_ >= channel.data_bus_until &&
            channel.data_bus_state != DataBusState::IDLE) {
            channel.data_bus_state = DataBusState::IDLE;
            // Defer IDLE tracing until end of tick to avoid spurious transitions
            channel.deferred_data_bus_idle_trace = true;
        }
    }
}

void LPDDR5MemoryController::finalize_bus_traces() {
    // Trace deferred IDLE transitions only if bus is still IDLE
    // This avoids spurious IDLE traces when a new operation starts on the same cycle
    for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
        Channel& channel = channels_[ch];

        if (channel.deferred_cmd_bus_idle_trace) {
            if (channel.cmd_bus_state == CommandBusState::IDLE) {
                trace_bus_state_change(ch, false, "IDLE", "cmd complete");
            }
            channel.deferred_cmd_bus_idle_trace = false;
        }

        if (channel.deferred_data_bus_idle_trace) {
            if (channel.data_bus_state == DataBusState::IDLE) {
                trace_bus_state_change(ch, true, "IDLE", "burst complete");
            }
            channel.deferred_data_bus_idle_trace = false;
        }
    }
}

void LPDDR5MemoryController::handle_refresh() {
    // DISABLED mode: no refresh at all
    if (refresh_mode_ == RefreshMode::DISABLED) {
        return;
    }

    const auto& timing = lpddr5_config_.timing;

    // Deadline enforcement (applies to all modes except DISABLED)
    if (deadline_enforcement_) {
        for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
            Channel& channel = channels_[ch];

            for (uint8_t b = 0; b < 16; ++b) {
                Bank& bank = channel.banks[b];

                // Refresh due: the scheduler has stopped issuing to this bank (refresh_due()), so
                // it drains. Refresh it once idle; close its open row first. An open-page bank
                // used to wait for IDLE forever, and a streamed bank was never refreshed.
                if (refresh_due(ch, b)) {
                    if (can_refresh(ch, b)) {
                        do_refresh(ch, b);
                        return;  // Only one refresh per cycle
                    }
                    if (bank.state == lpddr5::BankState::ACTIVE && can_precharge(ch, b, current_cycle_)) {
                        do_precharge(ch, b);
                        return;
                    }
                }
            }
        }
    }

    // Mode-specific scheduling
    switch (refresh_mode_) {
        case RefreshMode::AUTOMATIC:
            // Original behavior: opportunistic + proactive round-robin
            for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
                Channel& channel = channels_[ch];
                uint8_t next_bank = channel.next_refresh_bank;
                Bank& bank = channel.banks[next_bank];

                if (current_cycle_ >= bank.last_refresh + timing.tREFIpb) {
                    if (can_refresh(ch, next_bank)) {
                        do_refresh(ch, next_bank);
                        channel.next_refresh_bank = (next_bank + 1) % 16;
                        return;
                    }
                }
            }
            break;

        case RefreshMode::INTERVAL: {
            // Fixed interval mode: refresh at user-specified intervals
            uint64_t interval = refresh_interval_;
            if (interval == 0) {
                interval = timing.tREFIpb;  // Default to tREFIpb
            }

            if (current_cycle_ >= last_interval_refresh_ + interval) {
                // Do round-robin refresh across banks
                for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
                    Channel& channel = channels_[ch];
                    uint8_t next_bank = channel.next_refresh_bank;

                    if (can_refresh(ch, next_bank)) {
                        do_refresh(ch, next_bank);
                        channel.next_refresh_bank = (next_bank + 1) % 16;
                        last_interval_refresh_ = current_cycle_;
                        return;
                    }
                }
            }
            break;
        }

        case RefreshMode::OPPORTUNISTIC:
            // Only refresh when bus is idle (opportunistic only)
            for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
                Channel& channel = channels_[ch];

                // Check if bus is idle (no pending commands or data transfers)
                if (channel.cmd_bus_state == CommandBusState::IDLE &&
                    channel.data_bus_state == DataBusState::IDLE) {

                    uint8_t next_bank = channel.next_refresh_bank;
                    Bank& bank = channel.banks[next_bank];

                    // Only refresh if past the per-bank interval
                    if (current_cycle_ >= bank.last_refresh + timing.tREFIpb) {
                        if (can_refresh(ch, next_bank)) {
                            do_refresh(ch, next_bank);
                            channel.next_refresh_bank = (next_bank + 1) % 16;
                            return;
                        }
                    }
                }
            }
            break;

        case RefreshMode::EXPLICIT:
            // Do nothing - wait for inject_refresh() calls
            break;

        case RefreshMode::DISABLED:
            // Already handled above
            break;
    }
}

// ============================================================================
// Request scheduling
// ============================================================================

void LPDDR5MemoryController::schedule_requests() {
    // FR-FCFS, one command per channel per cycle (each channel has its own command bus):
    //   1. first ready: the oldest request whose CAS can issue now (a hit on an open row);
    //   2. otherwise the oldest request whose bank needs an ACTIVATE or PRECHARGE that can issue
    //      now. A row with pending hits is not closed for a conflict -- unless the conflicting
    //      request has waited longer than the starvation limit, and every pending hit on the row
    //      is younger than it.
    // It was FCFS on the head only: a request waiting on its bank blocked every other bank.
    if (pending_queue_.empty()) {
        // Nothing pending: WRITE mode ends (no write is pending), so the next request starts in READ mode
        // and a read arriving beside a lone write is served first.
        if (lpddr5_config_.write_batching)
            for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) channels_[ch].write_mode = false;
        return;
    }
    const auto& timing = lpddr5_config_.timing;
    const uint64_t starvation = 4ull * timing.tRC;
    bool issued_any = false;

    for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
        bool issued = false;

        // Write batching: the mode, and the one direction it serves (none: both, FR-FCFS).
        std::optional<RequestType> serves;
        if (lpddr5_config_.write_batching) {
            Channel& c = channels_[ch];
            uint32_t reads = 0, writes = 0;
            for (const MemoryRequest& r : pending_queue_)
                if (r.channel == ch) (r.type == RequestType::READ ? reads : writes)++;
            if (reads > 0) c.read_pending_at = current_cycle_;
            if (!c.write_mode && writes > 0) {
                const bool batch = writes >= lpddr5_config_.write_batch;
                const bool idle = reads == 0 && current_cycle_ - c.read_pending_at >= lpddr5_config_.read_idle_clocks;
                if (batch || idle) {
                    c.write_mode = true;
                    (batch ? stats_.write_mode_by_batch : stats_.write_mode_by_idle)++;
                }
            } else if (c.write_mode && writes == 0) {
                c.write_mode = false;
            }
            serves = c.write_mode ? RequestType::WRITE : RequestType::READ;
        }
        serving_ = serves;

        // 1. First ready: a CAS to an open row.
        for (auto it = pending_queue_.begin(); it != pending_queue_.end() && !issued; ++it) {
            MemoryRequest& req = *it;
            if (req.channel != ch || refresh_due(ch, req.bank)) continue;
            if (serves && req.type != *serves) continue;
            const Bank& bk = channels_[ch].banks[req.bank];
            const bool open = bk.state == lpddr5::BankState::ACTIVE ||
                              bk.state == lpddr5::BankState::READING ||
                              bk.state == lpddr5::BankState::WRITING;
            if (!open || bk.open_row != req.row) continue;
            const bool is_read = req.type == RequestType::READ;
            if (is_read ? !can_read(ch, req.bank, current_cycle_)
                        : !can_write(ch, req.bank, current_cycle_)) continue;
            if (is_read) do_read(ch, req.bank, req);
            else do_write(ch, req.bank, req);
            if (!req.triggered_activate) stats_.page_hits++;
            active_requests_.push_back(std::move(req));
            pending_queue_.erase(it);
            issued = true;
        }

        // 2. The oldest request that needs a row opened or closed.
        for (auto it = pending_queue_.begin(); it != pending_queue_.end() && !issued; ++it) {
            MemoryRequest& req = *it;
            if (req.channel != ch || refresh_due(ch, req.bank)) continue;
            if (serves && req.type != *serves) continue;
            const Bank& bk = channels_[ch].banks[req.bank];
            if (bk.state == lpddr5::BankState::IDLE) {
                if (!can_activate(ch, req.bank, current_cycle_)) continue;
                do_activate(ch, req.bank, req.row, req.id);
                // Only count as page_empty if this wasn't preceded by a page conflict
                if (!req.triggered_conflict) stats_.page_empty++;
                req.triggered_activate = true;
                issued = true;
            } else if (bk.state == lpddr5::BankState::ACTIVE && bk.open_row != req.row) {
                const bool starved = current_cycle_ >= req.submit_cycle + starvation;
                if (open_row_hit_pending(ch, req.bank) && !starved) continue;
                // Starvation lets a request close a row only from YOUNGER pending hits. An older
                // hit is the more starved of the two, and the oldest request needing the bank wins
                // its next ACTIVATE: closing its row reopens it at once, and starves this request
                // again (an ACTIVATE/PRECHARGE loop until the older hit is served).
                if (older_open_row_hit_pending(ch, req.bank, req)) continue;
                if (!can_precharge(ch, req.bank, current_cycle_)) continue;
                do_precharge(ch, req.bank);
                stats_.page_conflicts++;
                req.triggered_conflict = true;
                issued = true;
            }
            // ACTIVATING, PRECHARGING, REFRESHING, or a burst in flight on another row: wait.
        }
        issued_any = issued_any || issued;
    }
    serving_.reset();

    if (!issued_any) {
        stats_.stall_cycles++;
    }
}

// ============================================================================
// Request completion
// ============================================================================

void LPDDR5MemoryController::complete_requests() {
    auto it = active_requests_.begin();
    while (it != active_requests_.end()) {
        if (current_cycle_ >= it->complete_cycle && it->complete_cycle > 0) {
            // Request completed
            uint64_t latency = current_cycle_ - it->submit_cycle;
            stats_.total_latency += latency;

            // Track separate read/write latencies for calibration
            if (it->type == RequestType::READ) {
                stats_.read_latency_total += latency;
                stats_.read_latency_min = std::min(stats_.read_latency_min, latency);
                stats_.read_latency_max = std::max(stats_.read_latency_max, latency);
            } else {
                stats_.write_latency_total += latency;
                stats_.write_latency_min = std::min(stats_.write_latency_min, latency);
                stats_.write_latency_max = std::max(stats_.write_latency_max, latency);
            }

            // Track per-scenario latencies for transactional model calibration
            // Scenarios are mutually exclusive:
            //   - Page hit: row was already open (no activate, no conflict)
            //   - Page empty: bank was idle, needed activate (no conflict)
            //   - Page conflict: different row was open, needed precharge + activate
            if (it->triggered_conflict) {
                stats_.page_conflict_latency_total += latency;
                stats_.page_conflict_count++;
            } else if (it->triggered_activate) {
                stats_.page_empty_latency_total += latency;
                stats_.page_empty_count++;
            } else {
                stats_.page_hit_latency_total += latency;
                stats_.page_hit_count++;
            }

            // Call completion callback
            if (it->callback) {
                it->callback();
            }

            it = active_requests_.erase(it);
        } else {
            ++it;
        }
    }
}

// ============================================================================
// Invariant checking
// ============================================================================

void LPDDR5MemoryController::check_all_invariants() {
    for (uint8_t ch = 0; ch < lpddr5_config_.num_channels; ++ch) {
        check_timing_invariants(ch);
        check_bus_invariants(ch);

        for (uint8_t b = 0; b < 16; ++b) {
            check_bank_invariants(ch, b);
        }
    }
}

void LPDDR5MemoryController::check_bank_invariants(uint8_t channel, uint8_t bank) {
    const Bank& b = channels_[channel].banks[bank];
    const auto& timing = lpddr5_config_.timing;

    // INV-BANK-1: Only one row can be active per bank at any time
    // (This is implicit in our state machine - enforced by design)

    // INV-BANK-2: tRCD check for ACTIVE state
    if (b.state == lpddr5::BankState::ACTIVE && current_cycle_ < b.state_until) {
        // This shouldn't happen - we transitioned too early
        report_violation("INV-BANK-2",
            "Bank transitioned to ACTIVE before tRCD elapsed",
            channel, bank);
    }

    // INV-BANK-4: tRAS check
    if (b.state == lpddr5::BankState::PRECHARGING) {
        if (b.last_activate > 0 &&
            current_cycle_ < b.last_activate + timing.tRAS) {
            report_violation("INV-BANK-4",
                "PRECHARGE issued before tRAS elapsed",
                channel, bank);
        }
    }

    // INV-BANK-5: tWR check (write recovery)
    if (b.state == lpddr5::BankState::PRECHARGING && b.last_write_cmd > 0) {
        uint64_t write_done = b.last_write_cmd + timing.tWL + burst_cycles();
        if (current_cycle_ < write_done + timing.tWR) {
            report_violation("INV-BANK-5",
                "PRECHARGE issued before tWR elapsed after write",
                channel, bank);
        }
    }

    // INV-BANK-6: tRTP check (read to precharge)
    if (b.state == lpddr5::BankState::PRECHARGING && b.last_read_cmd > 0) {
        if (current_cycle_ < b.last_read_cmd + timing.tRTP) {
            report_violation("INV-BANK-6",
                "PRECHARGE issued before tRTP elapsed after read",
                channel, bank);
        }
    }
}

void LPDDR5MemoryController::check_timing_invariants(uint8_t channel) {
    const auto& ch = channels_[channel];
    const auto& timing = lpddr5_config_.timing;

    // INV-TIME-4: tFAW check
    int activate_count = 0;
    uint64_t window_start = (current_cycle_ > timing.tFAW) ?
                            current_cycle_ - timing.tFAW : 0;

    for (int i = 0; i < 4; ++i) {
        if (ch.activate_window[i] != lpddr5::kNever && ch.activate_window[i] >= window_start) {
            activate_count++;
        }
    }

    if (activate_count > 4) {
        report_violation("INV-TIME-4",
            "More than 4 ACTIVATEs in tFAW window",
            channel, 0);
    }
}

void LPDDR5MemoryController::check_bus_invariants(uint8_t channel) {
    const auto& ch = channels_[channel];

    // INV-CMD-1: One command per cycle
    // (Enforced by our command bus state machine)

    // INV-DATA-1: Data bus exclusive
    // (Enforced by our data bus state machine)

    // Check for impossible state combinations
    if (ch.data_bus_state == DataBusState::READ_BURST &&
        ch.last_was_write) {
        // Data bus says reading but we think we're writing
        // This could indicate a state tracking bug
    }
}

void LPDDR5MemoryController::report_violation(
    const std::string& id, const std::string& msg,
    uint8_t channel, uint8_t bank)
{
    lpddr5::InvariantViolation v;
    v.cycle = current_cycle_;
    v.invariant_id = id;
    v.message = msg;
    v.channel = channel;
    v.bank = bank;

    violations_.push_back(v);
}

// ============================================================================
// Tracing helpers
// ============================================================================

void LPDDR5MemoryController::trace_bank_state_change(
    uint8_t channel, uint8_t bank, lpddr5::BankState new_state, const std::string& reason)
{
    if (!tracing_enabled_) return;

    // Track resource state changes
    if (resource_tracker_) {
        // Compute unique bank ID: channel * 16 + bank
        uint32_t bank_id = channel * 16 + bank;

        sw::trace::ResourceState rs;
        switch (new_state) {
            case lpddr5::BankState::IDLE:
                rs = sw::trace::ResourceState::IDLE;
                break;
            case lpddr5::BankState::ACTIVATING:
            case lpddr5::BankState::PRECHARGING:
            case lpddr5::BankState::REFRESHING:
                rs = sw::trace::ResourceState::STALLED;
                break;
            case lpddr5::BankState::ACTIVE:
            case lpddr5::BankState::READING:
            case lpddr5::BankState::WRITING:
                rs = sw::trace::ResourceState::BUSY;
                break;
            default:
                rs = sw::trace::ResourceState::IDLE;
                break;
        }

        resource_tracker_->transition(
            sw::trace::ComponentType::LPDDR5_BANK,
            bank_id,
            rs,
            current_cycle_,
            0,
            reason
        );
    }
}

void LPDDR5MemoryController::trace_bus_state_change(
    uint8_t channel, bool is_data_bus, const std::string& state, const std::string& reason)
{
    if (!tracing_enabled_) return;

    if (resource_tracker_) {
        sw::trace::ComponentType bus_type = is_data_bus ?
            sw::trace::ComponentType::LPDDR5_DATA_BUS :
            sw::trace::ComponentType::LPDDR5_CMD_BUS;

        sw::trace::ResourceState rs = (state == "IDLE") ?
            sw::trace::ResourceState::IDLE :
            sw::trace::ResourceState::BUSY;

        resource_tracker_->transition(
            bus_type,
            channel,
            rs,
            current_cycle_,
            0,
            reason
        );
    }
}

void LPDDR5MemoryController::observe(CommandRecord::Kind kind, uint8_t channel, uint8_t bank,
                                     uint32_t row, uint32_t col, uint64_t duration,
                                     uint64_t data_start, uint64_t request_id, bool activated,
                                     bool conflicted) {
    if (!observer_) return;
    CommandRecord r;
    r.kind = kind;
    r.channel = channel;
    r.bank = bank;
    r.row = row;
    r.col = col;
    r.issue = current_cycle_;
    r.end = current_cycle_ + duration;
    if (kind == CommandRecord::Kind::Read || kind == CommandRecord::Kind::Write) {
        r.data_start = data_start;
        r.data_end = current_cycle_ + duration;
    }
    r.request_id = request_id;
    r.activated = activated;
    r.conflicted = conflicted;
    observer_(r);
}

void LPDDR5MemoryController::trace_command(
    uint8_t channel, uint8_t bank, const std::string& cmd,
    uint64_t duration, uint64_t request_id)
{
    if (!tracing_enabled_) return;

    // Create trace entry for the command
    uint32_t bank_id = channel * 16 + bank;

    // Determine transaction type
    sw::trace::TransactionType trans_type;
    if (cmd == "ACTIVATE") {
        trans_type = sw::trace::TransactionType::ACTIVATE;
    } else if (cmd == "READ") {
        trans_type = sw::trace::TransactionType::BURST_READ;
    } else if (cmd == "WRITE") {
        trans_type = sw::trace::TransactionType::BURST_WRITE;
    } else if (cmd == "PRECHARGE") {
        trans_type = sw::trace::TransactionType::PRECHARGE;
    } else if (cmd == "REFRESH") {
        trans_type = sw::trace::TransactionType::REFRESH;
    } else {
        trans_type = sw::trace::TransactionType::UNKNOWN;
    }

    sw::trace::TraceEntry entry(
        current_cycle_,
        sw::trace::ComponentType::LPDDR5_BANK,
        bank_id,
        trans_type,
        request_id
    );

    entry.complete(current_cycle_ + duration);
    entry.description = cmd + " Ch" + std::to_string(channel) + " Bank" + std::to_string(bank);

    // Add memory payload
    sw::trace::MemoryPayload payload;
    payload.location = sw::trace::MemoryLocation(0, 0, bank_id, sw::trace::ComponentType::LPDDR5_BANK);
    payload.latency_cycles = static_cast<uint32_t>(duration);
    entry.payload = payload;

    trace_entries_.push_back(entry);
}

// ============================================================================
// Refresh Control Implementation
// ============================================================================

void LPDDR5MemoryController::set_refresh_mode(RefreshMode mode) {
    refresh_mode_ = mode;
    // Reset interval tracking when changing modes
    if (mode == RefreshMode::INTERVAL) {
        last_interval_refresh_ = current_cycle_;
    }
}

void LPDDR5MemoryController::set_refresh_interval(uint64_t cycles) {
    refresh_interval_ = cycles;
    // Reset tracking to start fresh from current cycle
    last_interval_refresh_ = current_cycle_;
}

uint64_t LPDDR5MemoryController::cycles_until_deadline(uint8_t channel, uint8_t bank) const {
    if (channel >= lpddr5_config_.num_channels || bank >= 16) {
        return UINT64_MAX;
    }

    const auto& timing = lpddr5_config_.timing;
    const Bank& b = channels_[channel].banks[bank];

    // Deadline is 16 * tREFIpb after last refresh
    uint64_t deadline = b.last_refresh + 16 * timing.tREFIpb;

    if (current_cycle_ >= deadline) {
        return 0;  // Deadline passed
    }

    return deadline - current_cycle_;
}

bool LPDDR5MemoryController::refresh_pending(uint8_t channel, uint8_t bank) const {
    if (channel >= lpddr5_config_.num_channels || bank >= 16) {
        return false;
    }

    const auto& timing = lpddr5_config_.timing;
    const Bank& b = channels_[channel].banks[bank];

    // Refresh is pending if we're past tREFIpb since last refresh
    return current_cycle_ >= b.last_refresh + timing.tREFIpb;
}

uint32_t LPDDR5MemoryController::refresh_debt(uint8_t channel, uint8_t bank) const {
    if (channel >= lpddr5_config_.num_channels || bank >= 16) {
        return 0;
    }

    const auto& timing = lpddr5_config_.timing;
    const Bank& b = channels_[channel].banks[bank];

    // Calculate how many refresh intervals have passed since last refresh
    if (current_cycle_ <= b.last_refresh) {
        return 0;
    }

    uint64_t elapsed = current_cycle_ - b.last_refresh;
    return static_cast<uint32_t>(elapsed / timing.tREFIpb);
}

bool LPDDR5MemoryController::inject_refresh(uint8_t channel, int8_t bank) {
    if (channel >= lpddr5_config_.num_channels) {
        return false;
    }

    if (bank == -1) {
        // All-bank refresh: try to refresh all banks in sequence
        // For now, just refresh the next bank in round-robin order
        // A true all-bank refresh would block all banks simultaneously
        uint8_t next_bank = channels_[channel].next_refresh_bank;
        if (can_refresh(channel, next_bank)) {
            do_refresh(channel, next_bank);
            channels_[channel].next_refresh_bank = (next_bank + 1) % 16;
            return true;
        }
        return false;
    }

    if (bank >= 16) {
        return false;
    }

    // Per-bank refresh
    if (can_refresh(channel, static_cast<uint8_t>(bank))) {
        do_refresh(channel, static_cast<uint8_t>(bank));
        return true;
    }

    return false;
}

} // namespace sw::kpu::lpddr5
