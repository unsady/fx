//! Lists a configured provider's models from the models.dev catalog when the
//! provider names one with `models_dev`, merged with its declared
//! model_metadata. The provider's own route never comes from the catalog: the
//! catalog only describes models, so a changed catalog cannot send requests or
//! credentials anywhere else.
//!
//! The provider's part of the catalog is cached under
//! `~/.fx/model-catalogs/<id>.json` for an hour, so a model models.dev adds
//! shows up within the hour. A long-running fx reloads its model list hourly
//! behind the one it shows; a one-shot command such as `fx models` or `fx ask`
//! waits for the download when the cache is older. A refresh that fails keeps
//! using the older copy for another hour, so an unreachable models.dev does not
//! hold up every call until its timeout; with no copy the provider lists only
//! its declared models for that hour.

const std = @import("std");
const catalog = @import("../core/gateway/model_catalog.zig");
const definitions = @import("../core/config/configured_provider.zig");
const models_dev = @import("../core/config/models_dev.zig");
const host_target = @import("../core/hosts/target.zig");
const io_mod = @import("../core/shared/io.zig");
const profile_paths = @import("../core/shared/profile_paths.zig");
const debug_trace = @import("../core/shared/debug_trace.zig");
const gateway_client = @import("client.zig");
const chat_completions = @import("chat_completions.zig");
const gateway_provider = @import("../core/gateway/gateway_provider.zig");
const types = @import("../core/shared/types.zig");
const Allocator = std.mem.Allocator;

const default_url = "https://models.dev/api.json";
const test_url_env = "FX_TEST_MODELS_DEV_URL";
const cache_dir_name = "model-catalogs";
const refresh_interval_ms: i64 = std.time.ms_per_hour;
const fetch_timeout_ms: i64 = 30_000;
/// The whole catalog is about 6 MiB; this leaves room to grow.
const max_api_bytes = 32 * 1024 * 1024;
const max_cache_bytes = 4 * 1024 * 1024;

/// The configured provider's catalog with models.dev lookups. Borrows the
/// definition, which must outlive the provider.
pub fn provider(definition: *const definitions.Definition) catalog.Provider {
    var listed = chat_completions.model_catalog_provider(definition);
    listed.fetch_fn = fetch;
    listed.refresh_interval_ms = refresh_interval_ms;
    return listed;
}

fn fetch(raw: ?*anyopaque, alloc: Allocator, input: catalog.FetchInput) Allocator.Error!catalog.ProviderResult {
    if (input.cancel_flag) |flag| if (flag.load(.seq_cst)) return .{ .failure = .{ .category = .cancellation } };
    const definition: *const definitions.Definition = @ptrCast(@alignCast(raw.?));
    const id = definition.models_dev orelse return chat_completions.model_catalog_provider(definition).fetch(alloc, input);

    const listed = load(alloc, id, input.cancel_flag) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        debug_trace.logf("gateway", "models_dev catalog unavailable provider={s} error={s}", .{ id, @errorName(err) });
        if (input.cancel_flag) |flag| if (flag.load(.seq_cst)) return .{ .failure = .{ .category = .cancellation } };
        return chat_completions.model_catalog_provider(definition).fetch(alloc, input);
    };
    defer models_dev.free(alloc, listed);

    // What a request for each model goes by: its own settings over
    // `model_defaults`, as `metadata_for` gives them.
    var declared: std.ArrayList(definitions.ModelMetadata) = .empty;
    defer declared.deinit(alloc);
    for (definition.model_metadata) |own| try declared.append(alloc, definition.metadata_for(own.id).?);
    if (definition.model_defaults != null) for (listed) |model| {
        if (definition.model(model.id) != null) continue;
        if (definition.metadata_for(model.id)) |defaults| try declared.append(alloc, defaults);
    };

    const merged = try models_dev.merge(alloc, listed, declared.items, definition.protocol == .@"openai-chat-completions");
    defer models_dev.free(alloc, merged);
    return .{ .catalog = try entries(alloc, merged) };
}

/// Catalog entries for `models`, owned by the result.
fn entries(alloc: Allocator, models: []const models_dev.Model) Allocator.Error!std.ArrayList(catalog.ModelCatalogEntry) {
    var list: std.ArrayList(catalog.ModelCatalogEntry) = .empty;
    errdefer catalog.freeModelCatalog(alloc, &list);
    try list.ensureTotalCapacity(alloc, models.len);
    for (models) |model| {
        const id = try alloc.dupe(u8, model.id);
        errdefer alloc.free(id);
        const model_type = try alloc.dupe(u8, "language");
        errdefer alloc.free(model_type);
        var efforts: std.ArrayList(types.ReasoningEffort) = .empty;
        errdefer efforts.deinit(alloc);
        try efforts.appendSlice(alloc, model.reasoning_efforts);
        const vision = model.supports_vision orelse false;
        list.appendAssumeCapacity(.{
            .id = id,
            .model_type = model_type,
            .has_reasoning = (model.supports_reasoning orelse false) or model.reasoning_efforts.len != 0,
            .reasoning_efforts = efforts,
            .has_tool_use = model.supports_tool_use orelse false,
            // Chat completions sends images as inline base64 content parts,
            // so vision support implies file input through the same path.
            .has_vision = vision,
            .has_file_input = vision,
            .context_window = model.context_window orelse 0,
            .max_tokens = model.max_output_tokens orelse 0,
        });
    }
    return list;
}

/// The model ids `fx models` lists for a connection with a catalog.
pub fn cliCatalog(definition: *const definitions.Definition, alloc: Allocator, input: gateway_provider.CliModelCatalogInput, provenance: catalog.Provenance) gateway_provider.CliModelCatalogResult {
    const exhausted: gateway_provider.CliModelCatalogResult = .{ .failure = .{ .access = provenance.access, .anonymous_fallback_used = false, .failure = .{ .category = .resource_exhausted } } };
    const result = provider(definition).fetch(alloc, .{ .access = input.access, .endpoint = input.endpoint, .cancel_flag = input.cancel_flag }) catch return exhausted;
    switch (result) {
        .failure => |failure| return .{ .failure = .{ .access = provenance.access, .anonymous_fallback_used = false, .failure = failure } },
        .catalog => |fetched| {
            var listed = fetched;
            defer catalog.freeModelCatalog(alloc, &listed);
            const ids = catalog.projectModelIds(alloc, listed.items) catch return exhausted;
            return .{ .loaded = .{ .ids = ids, .provenance = provenance } };
        },
    }
}

/// The provider's models from a fresh cache, else from models.dev, else from
/// an older cache, which then counts as fresh unless the caller cancelled the
/// refresh. Caller owns the result.
fn load(alloc: Allocator, id: []const u8, cancel_flag: ?*std.atomic.Value(bool)) ![]const models_dev.Model {
    if (comptime host_target.is_wasm) return error.ModelsDevUnavailable;

    const cached = readCache(alloc, id) catch |err| blk: {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        debug_trace.logf("gateway", "models_dev cache unreadable provider={s} error={s}", .{ id, @errorName(err) });
        break :blk null;
    };
    defer if (cached) |entry| alloc.free(entry.models_json);

    if (cached) |entry| {
        const age = io_mod.milliTimestamp() - entry.saved_ms;
        // A fresh copy that does not parse is downloaded again.
        if (age >= 0 and age < refresh_interval_ms) {
            if (models_dev.parse(alloc, entry.models_json)) |models| return models else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                debug_trace.logf("gateway", "models_dev cache invalid provider={s} error={s}", .{ id, @errorName(err) });
            }
        }
    }

    const downloaded = download(alloc, id, cancel_flag) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const cancelled = if (cancel_flag) |flag| flag.load(.seq_cst) else false;
        // An empty copy stands for a failed first download for the hour, so
        // each one-shot command does not wait for the timeout again.
        const entry = cached orelse {
            if (!cancelled) writeCache(alloc, id, "{}") catch |write_err| {
                if (write_err == error.OutOfMemory) return error.OutOfMemory;
            };
            return err;
        };
        debug_trace.logf("gateway", "models_dev refresh failed provider={s} error={s}; using cached copy", .{ id, @errorName(err) });
        if (!cancelled) writeCache(alloc, id, entry.models_json) catch |write_err| {
            if (write_err == error.OutOfMemory) return error.OutOfMemory;
            debug_trace.logf("gateway", "models_dev cache not saved provider={s} error={s}", .{ id, @errorName(write_err) });
        };
        return models_dev.parse(alloc, entry.models_json);
    };
    defer alloc.free(downloaded);

    writeCache(alloc, id, downloaded) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        debug_trace.logf("gateway", "models_dev cache not saved provider={s} error={s}", .{ id, @errorName(err) });
    };
    return models_dev.parse(alloc, downloaded);
}

/// The provider's `models` object from a fresh download. Caller owns it.
fn download(alloc: Allocator, id: []const u8, cancel_flag: ?*std.atomic.Value(bool)) ![]u8 {
    const entry = try downloadProvider(alloc, id, cancel_flag);
    alloc.free(entry.name);
    if (entry.api) |api| alloc.free(api);
    if (entry.env) |env| alloc.free(env);
    return entry.models_json;
}

fn downloadProvider(alloc: Allocator, id: []const u8, cancel_flag: ?*std.atomic.Value(bool)) !models_dev.Provider {
    const url = io_mod.getenv(test_url_env) orelse default_url;
    if (io_mod.getenv(test_url_env) != null and !gateway_client.isLoopbackHttpUrl(url)) return error.InvalidModelsDevTestUrl;

    var fallback_cancel = std.atomic.Value(bool).init(false);
    const deadline = std.Io.Clock.Timestamp.fromNow(io_mod.getIo(), .{
        .clock = .awake,
        .raw = .fromMilliseconds(fetch_timeout_ms),
    });
    var operation = Download{ .alloc = alloc, .url = url };
    var body = try gateway_client.runBoundedHttpOperation(Body, alloc, cancel_flag orelse &fallback_cancel, deadline, &operation);
    defer body.deinit(alloc);

    var entry = try models_dev.extract(alloc, body.bytes, id) orelse return error.UnknownModelsDevProvider;
    errdefer entry.deinit(alloc);
    if (entry.models_json.len > max_cache_bytes) return error.ModelsDevCatalogTooLarge;
    return entry;
}

const Body = struct {
    bytes: []u8,

    pub fn deinit(self: *Body, alloc: Allocator) void {
        alloc.free(self.bytes);
        self.* = undefined;
    }
};

const Download = struct {
    alloc: Allocator,
    url: []const u8,

    pub fn run(self: *@This()) !Body {
        var client: std.http.Client = .{ .allocator = self.alloc, .io = io_mod.getIo() };
        defer client.deinit();
        // Pages of the buffer that the response never reaches stay untouched.
        const buffer = try self.alloc.alloc(u8, max_api_bytes + 1);
        defer self.alloc.free(buffer);
        var body = std.Io.Writer.fixed(buffer);
        const result = gateway_client.fetchWithClient(&client, .{
            .location = .{ .url = self.url },
            .method = .GET,
            .headers = .{ .user_agent = .{ .override = gateway_client.user_agent } },
            .extra_headers = &.{.{ .name = "accept", .value = "application/json" }},
            .response_writer = &body,
            .redirect_behavior = .unhandled,
        }) catch |err| switch (err) {
            error.WriteFailed => return error.ModelsDevCatalogTooLarge,
            else => return err,
        };
        if (result.status != .ok) return error.ModelsDevUnavailable;
        const received = body.buffered();
        if (received.len > max_api_bytes) return error.ModelsDevCatalogTooLarge;
        return .{ .bytes = try self.alloc.dupe(u8, received) };
    }
};

const Cached = struct {
    models_json: []u8,
    saved_ms: i64,
};

fn cacheFile(buffer: []u8, id: []const u8) ![]const u8 {
    return std.mem.print(buffer, "{s}.json", .{id});
}

fn readCache(alloc: Allocator, id: []const u8) !?Cached {
    const home = io_mod.homeDir() orelse return null;
    var home_dir = std.Io.Dir.openDirAbsolute(io_mod.getIo(), profile_paths.rootParent(home), .{}) catch |err| {
        if (err == error.FileNotFound) return null;
        return err;
    };
    defer home_dir.close(io_mod.getIo());
    var profile_dir = home_dir.openDir(io_mod.getIo(), profile_paths.rootName(), .{ .follow_symlinks = false }) catch |err| {
        if (err == error.FileNotFound) return null;
        return err;
    };
    defer profile_dir.close(io_mod.getIo());
    var cache_dir = profile_dir.openDir(io_mod.getIo(), cache_dir_name, .{ .follow_symlinks = false }) catch |err| {
        if (err == error.FileNotFound) return null;
        return err;
    };
    defer cache_dir.close(io_mod.getIo());
    return readCached(alloc, cache_dir, id);
}

fn readCached(alloc: Allocator, dir: std.Io.Dir, id: []const u8) !?Cached {
    var name_buffer: [definitions.max_id_bytes + 8]u8 = undefined;
    const name = try cacheFile(&name_buffer, id);
    var file = io_mod.openExistingRegularFile(dir, name, .read_only) catch |err| {
        if (err == error.FileNotFound) return null;
        return err;
    };
    defer file.close(io_mod.getIo());
    const stat = try file.stat(io_mod.getIo());
    if (stat.kind != .file or stat.nlink != 1) return error.InvalidModelsDevCache;
    return .{
        .models_json = try io_mod.readFileToEnd(alloc, &file, max_cache_bytes),
        .saved_ms = stat.mtime.toMilliseconds(),
    };
}

fn writeCache(alloc: Allocator, id: []const u8, models_json: []const u8) !void {
    const home = io_mod.homeDir() orelse return;
    var home_dir = try std.Io.Dir.openDirAbsolute(io_mod.getIo(), profile_paths.rootParent(home), .{ .iterate = true });
    defer home_dir.close(io_mod.getIo());
    var profile_dir = try io_mod.openOrCreateVerifiedPrivateDirFromDir(home_dir, profile_paths.rootName());
    defer profile_dir.close();
    var cache_dir = try io_mod.openOrCreateVerifiedPrivateDir(&profile_dir, cache_dir_name);
    defer cache_dir.close();
    try writeCached(alloc, &cache_dir, id, models_json);
}

fn writeCached(alloc: Allocator, dir: *io_mod.VerifiedDir, id: []const u8, models_json: []const u8) !void {
    var name_buffer: [definitions.max_id_bytes + 8]u8 = undefined;
    try io_mod.durableReplaceVerified(alloc, dir, try cacheFile(&name_buffer, id), models_json);
}

test "models.dev cache round trips a provider's models" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var dir = try io_mod.openOrCreateVerifiedPrivateDirFromDir(tmp.dir, cache_dir_name);
    defer dir.close();

    try std.testing.expect(try readCached(alloc, dir.dir, "opencode-go") == null);
    try writeCached(alloc, &dir, "opencode-go", "{\"m\":{\"tool_call\":true}}");
    const cached = (try readCached(alloc, dir.dir, "opencode-go")).?;
    defer alloc.free(cached.models_json);
    try std.testing.expectEqualStrings("{\"m\":{\"tool_call\":true}}", cached.models_json);
    try std.testing.expect(cached.saved_ms > 0);
}

test "models.dev provider lists declared models without a catalog id" {
    const alloc = std.testing.allocator;
    var registry = try definitions.Registry.parse_json(alloc,
        \\{"local":{"protocol":"openai-chat-completions","base_url":"http://localhost:1234/v1","auth":{"type":"none"},"model_metadata":{"small":{"supports_vision":true}}}}
    );
    defer registry.deinit(alloc);
    const listed = provider(registry.get("local").?);
    var fetched = try listed.fetch(alloc, .{ .endpoint = "unused" });
    defer catalog.freeModelCatalog(alloc, &fetched.catalog);
    try std.testing.expectEqual(@as(usize, 1), fetched.catalog.items.len);
    try std.testing.expect(fetched.catalog.items[0].has_vision);
}
