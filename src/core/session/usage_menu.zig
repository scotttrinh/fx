//! Navigation state of `/usage` and the background read for its session view.

const std = @import("std");
const builtin = @import("builtin");
const usage = @import("../../usage/usage.zig");
const types = @import("../shared/types.zig");
const io_mod = @import("../shared/io.zig");
const debug_trace = @import("../shared/debug_trace.zig");
const session_adapter = @import("session_adapter.zig");
const fuzzy_match = @import("../shared/fuzzy_match.zig");
const list_window = @import("../shared/list_window.zig");

const NameMatches = struct {
    source: union(enum) {
        models: []const usage.report.ModelRow,
        shares: []const usage.codex.Share,
        products: []const usage.grok.Product,
    },
    query: []const u8,

    pub fn matchAt(self: NameMatches, position: usize) ?fuzzy_match.Match {
        const text = switch (self.source) {
            .models => |items| items[position].model,
            .shares => |items| items[position].name,
            .products => |items| items[position].name,
        };
        return fuzzy_match.match(self.query, &.{.{ .text = text }});
    }
};

pub const NameFilter = fuzzy_match.Filter(NameMatches);

pub fn modelFilter(models: []const usage.report.ModelRow, query: []const u8) NameFilter {
    return .init(.{ .source = .{ .models = models }, .query = query }, models.len);
}

fn codexModelFilter(shares: []const usage.codex.Share, query: []const u8) NameFilter {
    return .init(.{ .source = .{ .shares = shares }, .query = query }, shares.len);
}

pub fn grokProductFilter(products: []const usage.grok.Product, query: []const u8) NameFilter {
    return .init(.{ .source = .{ .products = products }, .query = query }, products.len);
}

pub fn filterCount(filter: NameFilter) usize {
    return filter.count();
}

pub fn filterAtWithCount(filter: NameFilter, display_index: usize) struct { count: usize, raw_index: ?usize } {
    var count: usize = 0;
    var raw_index: ?usize = null;
    for (0..filter.len) |position| {
        if (!filter.keeps(position)) continue;
        if (count == display_index) raw_index = position;
        count += 1;
    }
    return .{ .count = count, .raw_index = raw_index };
}

pub fn filterAt(filter: NameFilter, display_index: usize) ?usize {
    return filter.at(display_index);
}

pub fn filterKeeps(filter: NameFilter, raw_index: usize) bool {
    return filter.keeps(raw_index);
}

pub fn codexModelCount(
    snapshot: *const usage.Snapshot,
    period: usage.Period,
    query: []const u8,
) usize {
    var raw_buf: [usage.codex.max_shares]usage.codex.Share = undefined;
    const raw = snapshot.codexModelShares(period, &raw_buf);
    return filterCount(codexModelFilter(raw, query));
}

pub fn filteredCodexShares(
    snapshot: *const usage.Snapshot,
    period: usage.Period,
    query: []const u8,
    buf: *[usage.codex.max_shares]usage.codex.Share,
) []usage.codex.Share {
    var raw_buf: [usage.codex.max_shares]usage.codex.Share = undefined;
    const raw = snapshot.codexModelShares(period, &raw_buf);
    const filter = codexModelFilter(raw, query);
    var count: usize = 0;
    for (0..raw.len) |i| {
        if (!filterKeeps(filter, i)) continue;
        buf[count] = raw[i];
        count += 1;
    }
    return buf[0..count];
}

pub const Tab = enum {
    today,
    days_7,
    month,
    provider,
    session,

    pub fn label(self: Tab) []const u8 {
        return if (self.period()) |p| p.label() else @tagName(self);
    }

    fn period(self: Tab) ?usage.Period {
        return switch (self) {
            .today => .today,
            .days_7 => .days_7,
            .month => .month,
            .provider, .session => null,
        };
    }
};

pub const session_tab_available = !builtin.single_threaded;

pub fn tabsFor(snapshot: ?*const usage.Snapshot) []const Tab {
    const has_periods = if (snapshot) |s|
        s.status != .unavailable and switch (s.scope orelse .member) {
            .codex => s.codexBreakdown() != null,
            .grok => false,
            else => true,
        }
    else
        true;
    return if (has_periods)
        (if (session_tab_available) &.{ .session, .today, .days_7, .month } else &.{ .today, .days_7, .month })
    else
        (if (session_tab_available) &.{ .session, .provider } else &.{.provider});
}

pub fn activeTab(tabs: []const Tab, period: usage.Period, session: bool) Tab {
    if (session) return .session;
    for (tabs) |tab| {
        if (tab == .provider or tab.period() == period) return tab;
    }
    unreachable;
}

pub const SessionView = union(enum) {
    loading,
    unavailable,
    failed,
    ready: types.Usage,
};

const SessionRead = struct {
    const alloc = std.heap.c_allocator;
    home: []u8,
    id: []u8,
    task: std.Io.Future(void) = undefined,
    cancel: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    result: SessionView = undefined,

    fn start(home: []const u8, id: []const u8) !*SessionRead {
        const read = try alloc.create(SessionRead);
        errdefer alloc.destroy(read);
        const owned_home = try alloc.dupe(u8, home);
        errdefer alloc.free(owned_home);
        const owned_id = try alloc.dupe(u8, id);
        errdefer alloc.free(owned_id);
        read.* = .{ .home = owned_home, .id = owned_id };
        read.task = try io_mod.getIo().concurrent(run, .{read});
        return read;
    }

    fn run(self: *SessionRead) void {
        self.result = self.readTotals() catch |err| result: {
            if (err != error.Canceled) debug_trace.logf("usage", "session usage read failed: {s}", .{@errorName(err)});
            break :result .failed;
        };
        self.done.store(true, .release);
    }

    fn readTotals(self: *SessionRead) !SessionView {
        var store = try session_adapter.Store.open(alloc, self.home);
        defer store.deinit(alloc);
        return .{ .ready = try store.sessionTreeUsage(alloc, self.id, &self.cancel) };
    }

    fn destroy(self: *SessionRead) void {
        self.task.await(io_mod.getIo());
        alloc.free(self.id);
        alloc.free(self.home);
        alloc.destroy(self);
    }
};

pub const State = struct {
    active: bool = false,
    session_view: ?SessionView = null,
    session_read: ?*SessionRead = null,
    /// The period the model table lists. Kept across opens.
    period: usage.Period = .month,
    selected_model: usize = 0,
    model_window_start: usize = 0,
    /// Whether the selected model's detail screen is open.
    detail: bool = false,
    snapshot: ?usage.Snapshot = null,
    /// The dashboard generation `snapshot` was built from.
    generation: u64 = 0,

    /// Takes ownership of `snapshot`.
    pub fn open(self: *State, snapshot: usage.Snapshot, generation: u64) void {
        if (self.snapshot) |*old| old.deinit();
        self.* = .{
            .active = true,
            .session_view = if (session_tab_available) .loading else null,
            .session_read = self.session_read,
            .period = self.period,
            .snapshot = snapshot,
            .generation = generation,
        };
    }

    /// Replaces the snapshot, keeping the selected model by name when it is
    /// still listed under `query`. Takes ownership of `snapshot`.
    pub fn replace(self: *State, snapshot: usage.Snapshot, generation: u64, query: []const u8) void {
        const old_selected = self.selectedModelName(query);
        const models = snapshot.of(self.period).models;
        const filter = modelFilter(models, query);
        const count = filterCount(filter);
        const found = findFilteredModel(models, filter, old_selected);
        const selected = found orelse @min(self.selected_model, count -| 1);
        // Codex has no selection; its list keeps its scroll position.
        const keeps_scroll = snapshot.scope == .codex;
        // Look the name up before the old snapshot is freed.
        if (self.snapshot) |*old| old.deinit();
        self.snapshot = snapshot;
        self.generation = generation;
        self.selected_model = selected;
        if (!keeps_scroll) self.model_window_start = @min(self.model_window_start, selected);
        // A detail screen whose model left the list goes back to the table.
        if (found == null) self.detail = false;
    }

    pub fn close(self: *State) void {
        if (self.snapshot) |*old| old.deinit();
        self.leaveSessionView();
        self.* = .{ .period = self.period, .session_read = self.session_read };
    }

    pub fn deinit(self: *State) void {
        self.close();
        if (self.session_read) |read| read.destroy();
        self.session_read = null;
    }

    pub fn cycleTab(self: *State, delta: i32) bool {
        if (!self.active or self.detail or delta == 0) return false;
        const tabs = tabsFor(if (self.snapshot) |*snapshot| snapshot else null);
        if (tabs.len < 2) return false;
        const active = activeTab(tabs, self.period, self.session_view != null);
        const index = std.mem.findScalar(Tab, tabs, active) orelse unreachable;
        const next = tabs[if (delta < 0) (index + tabs.len - 1) % tabs.len else (index + 1) % tabs.len];
        if (next == .session) {
            self.session_view = .loading;
        } else {
            self.leaveSessionView();
            if (next.period()) |period| _ = self.setPeriod(period);
        }
        return true;
    }

    fn leaveSessionView(self: *State) void {
        self.session_view = null;
        if (self.session_read) |read| read.cancel.store(true, .release);
    }

    pub fn needsSessionRead(self: *const State) bool {
        const view = self.session_view orelse return false;
        return view == .loading;
    }

    pub fn collectSessionView(self: *State, home: ?[]const u8, id: ?[]const u8) bool {
        if (comptime builtin.single_threaded) {
            if (!self.needsSessionRead()) return false;
            self.session_view = .unavailable;
            return true;
        }
        if (self.session_read) |read| {
            if (!read.done.load(.acquire)) return false;
            const use_result = !read.cancel.load(.acquire);
            const result = read.result;
            read.destroy();
            self.session_read = null;
            if (use_result) {
                self.session_view = result;
                return true;
            }
        }
        if (!self.needsSessionRead()) return false;
        if (home != null and id != null) {
            self.session_read = SessionRead.start(home.?, id.?) catch |err| {
                debug_trace.logf("usage", "session usage read did not start: {s}", .{@errorName(err)});
                self.session_view = .failed;
                return true;
            };
            return false;
        }
        self.session_view = .unavailable;
        return true;
    }

    /// Lists `period` in the model table. Each period lists other models,
    /// so the selection starts over. Returns whether anything changed.
    pub fn setPeriod(self: *State, period: usage.Period) bool {
        if (!self.active or self.session_view != null or self.detail or period == self.period) return false;
        self.period = period;
        self.selected_model = 0;
        self.model_window_start = 0;
        return true;
    }

    pub fn resetForQuery(self: *State) void {
        if (!self.active) return;
        self.detail = false;
        self.selected_model = 0;
        self.model_window_start = 0;
    }

    /// Restores the selection in the unfiltered list when Ctrl+C clears the query,
    /// so an open detail screen stays on the same model.
    pub fn preserveSelectionAfterQueryClear(self: *State, prev_name: ?[]const u8) void {
        if (!self.active) return;
        const models = self.listedModels();
        const selected = findModel(models, prev_name) orelse 0;
        self.selected_model = selected;
        self.model_window_start = @min(self.model_window_start, selected);
    }

    /// ↑↓ in the table or on a detail screen (the next model's details).
    /// The Codex list has no selection, so ↑↓ scrolls it.
    pub fn moveModel(self: *State, delta: i32, visible_model_rows: usize, query: []const u8) bool {
        if (!self.active or self.session_view != null or delta == 0) return false;
        if (self.snapshot) |*s| if (s.scope == .codex) return self.scrollCodex(s, delta, visible_model_rows, query);
        const count = self.filteredModelCount(query);
        if (count == 0) return false;
        const clamped = @min(self.selected_model, count - 1);
        const next = if (delta > 0)
            @min(clamped +| 1, count - 1)
        else
            clamped -| 1;
        if (next == self.selected_model) return false;
        self.selected_model = next;
        self.keepSelectionVisible(count, visible_model_rows);
        return true;
    }

    /// Enter: the selected model's detail screen.
    pub fn openDetail(self: *State, query: []const u8) bool {
        if (!self.active or self.session_view != null or self.detail) return false;
        const count = self.filteredModelCount(query);
        if (count == 0) return false;
        self.selected_model = @min(self.selected_model, count - 1);
        self.detail = true;
        return true;
    }

    /// Esc on a detail screen: back to the table.
    pub fn closeDetail(self: *State) bool {
        if (self.session_view != null or !self.detail) return false;
        self.detail = false;
        return true;
    }

    fn listedModels(self: *const State) []const usage.report.ModelRow {
        return if (self.snapshot) |*s| s.of(self.period).models else &.{};
    }

    fn filteredModelCount(self: *const State, query: []const u8) usize {
        return filterCount(modelFilter(self.listedModels(), query));
    }

    pub fn selectedModelName(self: *const State, query: []const u8) ?[]const u8 {
        const models = self.listedModels();
        if (models.len == 0) return null;
        const filter = modelFilter(models, query);
        const info = filterAtWithCount(filter, self.selected_model);
        if (info.count == 0) return null;
        const raw_index = info.raw_index orelse filter.at(info.count - 1) orelse return null;
        return models[raw_index].model;
    }

    fn scrollCodex(self: *State, snapshot: *const usage.Snapshot, delta: i32, visible_model_rows: usize, query: []const u8) bool {
        var buf: [usage.codex.max_shares]usage.codex.Share = undefined;
        const total = filteredCodexShares(snapshot, self.period, query, &buf).len;
        const last_start = total -| @max(visible_model_rows, 1);
        const start = @min(self.model_window_start, last_start);
        const next = if (delta > 0) @min(start +| 1, last_start) else start -| 1;
        if (next == self.model_window_start) return false;
        self.model_window_start = next;
        return true;
    }

    fn keepSelectionVisible(self: *State, count: usize, visible_model_rows: usize) void {
        const visible: u16 = @intCast(@min(@max(visible_model_rows, 1), std.math.maxInt(u16)));
        self.model_window_start = list_window.updateEdgeStart(self.model_window_start, count, self.selected_model, visible);
    }
};

fn findModel(models: []const usage.report.ModelRow, target: ?[]const u8) ?usize {
    const name = target orelse return null;
    for (models, 0..) |model, index| {
        if (std.mem.eql(u8, model.model, name)) return index;
    }
    return null;
}

fn findFilteredModel(
    models: []const usage.report.ModelRow,
    filter: NameFilter,
    target: ?[]const u8,
) ?usize {
    const name = target orelse return null;
    var display_index: usize = 0;
    for (models, 0..) |model, raw_index| {
        if (!filterKeeps(filter, raw_index)) continue;
        if (std.mem.eql(u8, model.model, name)) return display_index;
        display_index += 1;
    }
    return null;
}

/// A snapshot whose every period lists `names`, highest cost first.
fn testSnapshot(names: []const []const u8) !usage.Snapshot {
    const alloc = std.testing.allocator;
    var views: [usage.Period.all.len]usage.View = undefined;
    for (usage.Period.all, 0..) |period, p| {
        var arena = std.heap.ArenaAllocator.init(alloc);
        const rows = try arena.allocator().alloc(usage.report.ModelRow, names.len);
        for (rows, names, 0..) |*row, name, i| {
            row.* = .{ .model = try arena.allocator().dupe(u8, name), .totals = .{ .total_cost = @floatFromInt(10 - i) } };
        }
        views[p] = .{
            .arena = arena,
            .period = period,
            .models = rows,
            .totals = .{},
            .today_current = true,
            .finished_current = true,
            .fetched_at_ms = 0,
            .budget = null,
        };
    }
    return .{
        .arena = std.heap.ArenaAllocator.init(alloc),
        .views = views,
        .status = .ready,
        .label = "",
        .now_ms = 0,
    };
}

test "a refresh keeps the selected model by name" {
    var state: State = .{};
    defer state.close();
    state.open(try testSnapshot(&.{ "a", "b", "c" }), 1);
    try std.testing.expect(state.cycleTab(-1));
    try std.testing.expectEqual(usage.Period.month, state.period);
    try std.testing.expect(state.moveModel(1, 5, ""));
    try std.testing.expect(state.openDetail(""));
    state.replace(try testSnapshot(&.{ "c", "b" }), 2, "");
    try std.testing.expectEqual(@as(usize, 1), state.selected_model);
    try std.testing.expect(state.detail);
    // The detail screen's model left the list: back to the table.
    state.replace(try testSnapshot(&.{"z"}), 3, "");
    try std.testing.expectEqual(@as(usize, 0), state.selected_model);
    try std.testing.expect(!state.detail);

    // Filtered refresh keeps the selected model by name under query "op" and drops detail when it leaves.
    state.open(try testSnapshot(&.{ "anthropic/claude-opus-4-6", "openai/gpt-5", "anthropic/claude-sonnet-4-5" }), 4);
    try std.testing.expect(state.cycleTab(-1));
    try std.testing.expect(state.moveModel(1, 5, "op"));
    try std.testing.expect(state.openDetail("op"));
    state.replace(try testSnapshot(&.{ "anthropic/claude-opus-4-6", "anthropic/claude-sonnet-4-5", "openai/gpt-5" }), 5, "op");
    try std.testing.expectEqual(@as(usize, 2), state.selected_model);
    try std.testing.expect(state.detail);
    state.replace(try testSnapshot(&.{ "anthropic/claude-opus-4-6", "anthropic/claude-sonnet-4-5" }), 6, "op");
    try std.testing.expectEqual(@as(usize, 1), state.selected_model);
    try std.testing.expect(!state.detail);
}

test "Tab changes the listed period only from the table" {
    var state: State = .{};
    defer state.close();
    state.open(try testSnapshot(&.{ "a", "b" }), 1);
    try std.testing.expect(state.cycleTab(-1));
    _ = state.moveModel(1, 5, "");
    try std.testing.expect(state.setPeriod(.today));
    try std.testing.expectEqual(@as(usize, 0), state.selected_model);
    try std.testing.expect(!state.setPeriod(.today));
    try std.testing.expect(state.openDetail(""));
    try std.testing.expect(!state.setPeriod(.days_7));
    try std.testing.expect(state.closeDetail());
    try std.testing.expect(!state.closeDetail());
    state.close();
    // The period survives closing and reopening.
    state.open(try testSnapshot(&.{"a"}), 2);
    try std.testing.expect(state.needsSessionRead());
    try std.testing.expectEqual(usage.Period.today, state.period);
}

/// A Codex snapshot whose month lists five models, largest first.
fn codexTestSnapshot() !usage.Snapshot {
    var snapshot = try testSnapshot(&.{});
    snapshot.scope = .codex;
    snapshot.codex_usage = .{ .plan = "plus", .breakdown = .{ .days = &.{.{ .day = 0, .models = &.{
        .{ .model = "a", .speed = "fast", .value = 5 },
        .{ .model = "b", .speed = "fast", .value = 4 },
        .{ .model = "c", .speed = "fast", .value = 3 },
        .{ .model = "d", .speed = "fast", .value = 2 },
        .{ .model = "e", .speed = "fast", .value = 1 },
    } }} } };
    return snapshot;
}

test "the Codex model list scrolls with ↑↓ and keeps its place on refresh" {
    var state: State = .{};
    defer state.close();
    state.open(try codexTestSnapshot(), 1);
    try std.testing.expect(state.cycleTab(-1));
    // Three of five rows fit: the window moves down twice, then stops.
    try std.testing.expect(state.moveModel(1, 3, ""));
    try std.testing.expect(state.moveModel(1, 3, ""));
    try std.testing.expect(!state.moveModel(1, 3, ""));
    try std.testing.expectEqual(@as(usize, 2), state.model_window_start);
    try std.testing.expectEqual(@as(usize, 0), state.selected_model);
    // A refresh keeps the scroll position.
    state.replace(try codexTestSnapshot(), 2, "");
    try std.testing.expectEqual(@as(usize, 2), state.model_window_start);
    try std.testing.expect(state.moveModel(-1, 3, ""));
    try std.testing.expect(state.moveModel(-1, 3, ""));
    try std.testing.expect(!state.moveModel(-1, 3, ""));
    // A list that fits does not scroll, and Enter opens nothing.
    try std.testing.expect(!state.moveModel(1, 5, ""));
    try std.testing.expect(!state.openDetail(""));
}

test "selection stays inside the visible model rows" {
    var state: State = .{};
    defer state.close();
    state.open(try testSnapshot(&.{ "a", "b", "c", "d" }), 1);
    try std.testing.expect(state.cycleTab(-1));
    _ = state.moveModel(1, 2, "");
    _ = state.moveModel(1, 2, "");
    try std.testing.expectEqual(@as(usize, 2), state.selected_model);
    try std.testing.expectEqual(@as(usize, 1), state.model_window_start);
    try std.testing.expect(!state.moveModel(1, 2, "") or state.selected_model == 3);
    state.close();
    try std.testing.expect(!state.active);
    try std.testing.expect(!state.moveModel(1, 2, ""));
    try std.testing.expect(!state.openDetail(""));
}

test "fuzzy filter covers AI Gateway models, Codex models, and Grok products and preserves selection across query clear" {
    var state: State = .{};
    defer state.close();
    state.open(try testSnapshot(&.{ "anthropic/claude-opus-4-6", "openai/gpt-5", "anthropic/claude-sonnet-4-5" }), 1);
    try std.testing.expect(state.cycleTab(-1));
    try std.testing.expectEqual(@as(usize, 3), state.filteredModelCount("op"));
    try std.testing.expectEqualStrings("anthropic/claude-opus-4-6", state.selectedModelName("op").?);
    try std.testing.expect(state.moveModel(1, 5, "op"));
    try std.testing.expectEqualStrings("openai/gpt-5", state.selectedModelName("op").?);
    try std.testing.expect(state.moveModel(1, 5, "op"));
    try std.testing.expectEqualStrings("anthropic/claude-sonnet-4-5", state.selectedModelName("op").?);
    try std.testing.expect(state.openDetail("op"));

    // Clearing the query preserves the selected model in detail view.
    const prev_name = state.selectedModelName("op");
    state.preserveSelectionAfterQueryClear(prev_name);
    try std.testing.expect(state.detail);
    try std.testing.expectEqual(@as(usize, 2), state.selected_model);
    try std.testing.expectEqualStrings("anthropic/claude-sonnet-4-5", state.selectedModelName("").?);

    // Empty filter blocks openDetail and clamps moveModel.
    try std.testing.expect(state.closeDetail());
    state.resetForQuery();
    try std.testing.expectEqual(@as(usize, 0), state.filteredModelCount("zzz"));
    try std.testing.expect(!state.moveModel(1, 5, "zzz"));
    try std.testing.expect(!state.openDetail("zzz"));

    // Codex filtering.
    var codex_state: State = .{};
    defer codex_state.close();
    var codex = try testSnapshot(&.{});
    codex.scope = .codex;
    codex.codex_usage = .{ .plan = "plus", .breakdown = .{ .days = &.{.{ .day = 0, .models = &.{
        .{ .model = "gpt-6-astra", .speed = "fast", .value = 5 },
        .{ .model = "gpt-6.1-sol", .speed = "standard", .value = 4 },
        .{ .model = "gpt-5.6-luna", .speed = "fast", .value = 3 },
    } }} } };
    codex_state.open(codex, 1);
    var share_buf: [usage.codex.max_shares]usage.codex.Share = undefined;
    const filtered_shares = filteredCodexShares(&codex_state.snapshot.?, .month, "sol", &share_buf);
    try std.testing.expectEqual(@as(usize, 1), filtered_shares.len);
    try std.testing.expectEqualStrings("gpt-6.1-sol", filtered_shares[0].name);

    // Grok product filtering.
    const grok_products = [_]usage.grok.Product{
        .{ .name = "grok build", .used_percent = 61.2 },
        .{ .name = "chat", .used_percent = 3.0 },
    };
    const grok_filter = grokProductFilter(&grok_products, "build");
    try std.testing.expectEqual(@as(usize, 1), grok_filter.count());
    try std.testing.expectEqualStrings("grok build", grok_products[grok_filter.at(0).?].name);
}
