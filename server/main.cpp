// OpenAI-compatible inference server.
//   POST /v1/chat/completions  (streaming SSE + non-streaming)
//   GET  /v1/models
//   GET  /health

#include "model.h"
#include "tokenizer.h"
#include "runtime.h"
#include "sampler.h"
#include "chat.h"
#include "vision.h"
#include "args.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "httplib.h"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <string>

using json = nlohmann::json;
using namespace questwend;

// FIFO mutex with a waiter count: lets a generating request detect that
// someone is queued (time-slice handoff) and guarantees the waiter actually
// gets the runtime when the holder yields (std::mutex makes no such promise).
struct TicketLock {
    std::mutex m;
    std::condition_variable cv;
    uint64_t next = 0, serving = 0;
    int waiting = 0;
    std::set<uint64_t> dead;   // abandoned tickets (lock_for timeouts)
    void lock() {
        std::unique_lock<std::mutex> lk(m);
        const uint64_t t = next++;
        ++waiting;
        cv.wait(lk, [&] { return serving == t; });
        --waiting;
    }
    // Bounded wait: take a ticket, give up after `d`. On timeout the ticket is
    // abandoned (unlock() skips it) and a later retry re-queues at the back —
    // fairness is traded for letting the waiter do work (SSE heartbeats,
    // disconnect checks) between attempts.
    bool lock_for(std::chrono::milliseconds d) {
        std::unique_lock<std::mutex> lk(m);
        const uint64_t t = next++;
        ++waiting;
        const bool got = cv.wait_for(lk, d, [&] { return serving == t; });
        --waiting;
        if (!got) dead.insert(t);
        return got;
    }
    void unlock() {
        std::lock_guard<std::mutex> lk(m);
        ++serving;
        while (dead.count(serving)) { dead.erase(serving); ++serving; }
        cv.notify_all();
    }
    bool contended() {
        std::lock_guard<std::mutex> lk(m);
        return waiting > 0;
    }
    bool busy() {   // held or has waiters (a fresh request would queue)
        std::lock_guard<std::mutex> lk(m);
        return next > serving;
    }
};

// dump JSON replacing invalid UTF-8 instead of throwing: a token budget can
// cut the output mid multi-byte character (byte-level BPE), and json::dump()
// on that fragment would otherwise escape the handler as an HTTP 500.
static std::string dumpj(const nlohmann::json & j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

static std::string now_id(const char * prefix) {
    auto t = std::chrono::system_clock::now().time_since_epoch().count();
    return std::string(prefix) + std::to_string(t);
}

// local wall-clock "HH:MM:SS" for request log lines
static std::string clock_hms() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

static std::vector<uint8_t> base64_decode(const std::string & in) {
    static int8_t tbl[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) tbl[i] = -1;
        const char * cs = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) tbl[(uint8_t) cs[i]] = (int8_t) i;
        init = true;
    }
    std::vector<uint8_t> out;
    out.reserve(in.size() * 3 / 4);
    int acc = 0, bits = 0;
    for (char c : in) {
        if (c == '=' || c == '\n' || c == '\r') continue;
        const int8_t v = tbl[(uint8_t) c];
        if (v < 0) continue;
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) ((acc >> bits) & 0xFF));
        }
    }
    return out;
}

// Timings in llama.cpp's shape (prompt_n counts the tokens actually prefilled,
// cache_n the reused prefix), merged with this server's own keys.
static void add_llama_timings(nlohmann::json & t, int n_prompt, int n_cached, int n_gen,
                              double prefill_ms, double gen_ms) {
    const int n_pf = n_prompt - n_cached;
    t["cache_n"]                = n_cached;
    t["prompt_n"]               = n_pf;
    t["prompt_ms"]              = prefill_ms;
    t["prompt_per_token_ms"]    = n_pf > 0 ? prefill_ms / n_pf : 0.0;
    t["prompt_per_second"]      = prefill_ms > 0 ? n_pf * 1000.0 / prefill_ms : 0.0;
    t["predicted_n"]            = n_gen;
    t["predicted_ms"]           = gen_ms;
    t["predicted_per_token_ms"] = n_gen > 0 ? gen_ms / n_gen : 0.0;
    t["predicted_per_second"]   = gen_ms > 0 ? n_gen * 1000.0 / gen_ms : 0.0;
}

// Split generated text at the first </think>: `reasoning` gets the text before
// it (the generation prompt pre-opens <think>, so output starts mid-block),
// the returned string is what follows. No </think> -> everything is content.
static std::string split_reasoning(const std::string & text, std::string & reasoning) {
    const size_t p = text.find("</think>");
    if (p == std::string::npos) {
        // a reply that opened <think> itself (lfm2, Mistral) and was cut off
        // inside it: all of it is reasoning
        const size_t lead = text.find_first_not_of(" \n");
        if (lead != std::string::npos && text.compare(lead, 7, "<think>") == 0) {
            reasoning = text.substr(lead + 7);
            while (!reasoning.empty() && reasoning.front() == '\n') reasoning.erase(0, 1);
            return "";
        }
        return text;
    }
    reasoning = text.substr(0, p);
    // lfm2 opens the block itself instead of the prompt pre-opening it
    const size_t lead = reasoning.find_first_not_of(" \n");
    if (lead != std::string::npos && reasoning.compare(lead, 7, "<think>") == 0)
        reasoning.erase(0, lead + 7);
    while (!reasoning.empty() && reasoning.front() == '\n') reasoning.erase(0, 1);
    while (!reasoning.empty() && (reasoning.back() == '\n' || reasoning.back() == ' ')) reasoning.pop_back();
    std::string rest = text.substr(p + 8);
    while (!rest.empty() && rest.front() == '\n') rest.erase(0, 1);
    return rest;
}

// Parse Qwen3.6-format tool calls out of generated text:
//   <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>...\n</function>\n</tool_call>
// Returns the text with the tool-call blocks removed; parsed calls go to `calls`
// as (name, arguments-json-string). Reasoning (<think>...</think>) is skipped.
//
// `param_kind` maps "tool\x1fparam" -> 1 if the tool schema declares the
// parameter as type "string". The XML format carries values untyped, so
// without the schema a string value that happens to parse as JSON (a file's
// JSON content, "123", "true") would be coerced to a non-string type and
// re-serialized — corrupting tool arguments. Schema-declared strings stay raw
// (same as llama.cpp's schema-aware parser).
struct ParsedToolCall { std::string name; std::string arguments; };

// ---- lfm2 tool calls: a Python call list, "[f(a='x', b=1), g()]" ----
// A small recursive-descent reader for the literals the model writes: quoted
// strings (either quote, backslash escapes), numbers, True/False/None, lists
// and dicts. Returns false on anything else; the caller keeps such a block as
// plain content rather than inventing arguments.
struct PyReader {
    const std::string & s;
    size_t i = 0;
    explicit PyReader(const std::string & src) : s(src) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; }
    bool eat(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    bool ident(std::string & out) {
        ws();
        const size_t b = i;
        while (i < s.size() && (isalnum((unsigned char) s[i]) || s[i] == '_' || s[i] == '.' || s[i] == '-')) ++i;
        out = s.substr(b, i - b);
        return !out.empty();
    }
    bool str(std::string & out) {
        ws();
        if (i >= s.size() || (s[i] != '\'' && s[i] != '"')) return false;
        const char q = s[i++];
        out.clear();
        while (i < s.size() && s[i] != q) {
            if (s[i] == '\\' && i + 1 < s.size()) {
                const char e = s[++i];
                out += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e;
                ++i;
            } else {
                out += s[i++];
            }
        }
        return eat(q);
    }
    bool value(json & v) {
        ws();
        if (i >= s.size()) return false;
        std::string t;
        if (s[i] == '\'' || s[i] == '"') { if (!str(t)) return false; v = t; return true; }
        if (s[i] == '[') {
            ++i; v = json::array();
            if (eat(']')) return true;
            do { json e; if (!value(e)) return false; v.push_back(e); } while (eat(','));
            return eat(']');
        }
        if (s[i] == '{') {
            ++i; v = json::object();
            if (eat('}')) return true;
            do {
                json k, e;
                if (!value(k) || !k.is_string() || !eat(':') || !value(e)) return false;
                v[k.get<std::string>()] = e;
            } while (eat(','));
            return eat('}');
        }
        if (!ident(t)) return false;
        if (t == "True")  { v = true;  return true; }
        if (t == "False") { v = false; return true; }
        if (t == "None")  { v = nullptr; return true; }
        try { v = json::parse(t); return v.is_number(); } catch (...) { return false; }
    }
    // [name(k=v, ...), ...]
    bool calls(std::vector<ParsedToolCall> & out) {
        if (!eat('[')) return false;
        if (eat(']')) return true;
        do {
            ParsedToolCall c;
            json args = json::object();
            if (!ident(c.name) || !eat('(')) return false;
            if (!eat(')')) {
                do {
                    std::string k; json v;
                    if (!ident(k) || !eat('=') || !value(v)) return false;
                    args[k] = v;
                } while (eat(','));
                if (!eat(')')) return false;
            }
            c.arguments = args.dump();
            out.push_back(std::move(c));
        } while (eat(','));
        return eat(']');
    }
};

// A JSON argument as the lfm2 template's format_arg_value writes it: strings
// in single quotes (unescaped, as the template does), objects as JSON, and the
// rest through Jinja's |string, i.e. Python's str().
static std::string py_literal(const json & v, bool top = true) {
    if (v.is_string())  return "'" + v.get<std::string>() + "'";
    if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
    if (v.is_null())    return "None";
    if (v.is_object() && top) return v.dump(-1, ' ', false);
    if (v.is_array() || v.is_object()) {
        const bool arr = v.is_array();
        std::string s = arr ? "[" : "{";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) s += ", ";
            first = false;
            if (!arr) s += "'" + it.key() + "': ";
            s += py_literal(*it, false);
        }
        return s + (arr ? "]" : "}");
    }
    return v.dump();
}

static std::string parse_tool_calls_lfm2(const std::string & text, std::vector<ParsedToolCall> & calls) {
    size_t scan = 0;
    const size_t think_end = text.rfind("</think>");
    if (think_end != std::string::npos) scan = think_end + 8;
    std::string out = text.substr(0, scan);
    size_t pos = scan;
    static const std::string open = "<|tool_call_start|>", close = "<|tool_call_end|>";
    while (true) {
        const size_t a = text.find(open, pos);
        if (a == std::string::npos) { out += text.substr(pos); break; }
        const size_t b = text.find(close, a);
        if (b == std::string::npos) { out += text.substr(pos); break; }
        out += text.substr(pos, a - pos);
        const std::string block = text.substr(a + open.size(), b - a - open.size());
        std::vector<ParsedToolCall> got;
        PyReader r(block);
        if (r.calls(got)) { r.ws(); }
        if (!got.empty() && r.i == block.size()) {
            for (auto & c : got) calls.push_back(std::move(c));
        } else {
            out += text.substr(a, b + close.size() - a);   // malformed: keep as content
        }
        pos = b + close.size();
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

// ---- inkling2 tool calls: one {"name":"NAME","args":{...}} per call block ----
// Returns the bodies that are no such call (malformed or cut off).
static std::string parse_tool_calls_inkling(const std::vector<std::string> & bodies,
                                            std::vector<ParsedToolCall> & calls) {
    std::string rest;
    for (const auto & body : bodies) {
        const auto j = nlohmann::ordered_json::parse(body, nullptr, false);
        if (!j.is_discarded() && j.is_object()) {
            const auto name = j.find("name"), args = j.find("args");
            if (name != j.end() && name->is_string() && args != j.end() && args->is_object()) {
                calls.push_back({ name->get<std::string>(), args->dump() });   // the model's key order
                continue;
            }
        }
        rest += body;
    }
    return rest;
}

// The declaration the inkling2 template renders: these four keys, sorted at every level.
static std::string inkling_tool_spec(const json & t) {
    const json & fn = t.contains("function") ? t["function"] : t;
    if (!fn.is_object() || !fn.contains("name")) throw std::runtime_error("a tool needs function.name");
    json spec = {{"name", fn["name"]}, {"description", ""}, {"parameters", json::object()}, {"type", "function"}};
    if (fn.contains("description") && fn["description"].is_string()) spec["description"] = fn["description"];
    if (fn.contains("parameters") && fn["parameters"].is_object())   spec["parameters"]  = fn["parameters"];
    if (t.contains("type") && t["type"].is_string() && !t["type"].get<std::string>().empty()) spec["type"] = t["type"];
    return spec.dump();
}

// A past call as the inkling2 template writes it: top-level argument keys
// sorted, nested values in the client's order.
static std::string inkling_call_body(const std::string & name, const json & fn) {
    using ojson = nlohmann::ordered_json;
    std::map<std::string, std::string> args;
    if (fn.contains("arguments")) {
        const auto & a = fn["arguments"];
        const std::string src = a.is_string() ? a.get<std::string>() : a.dump();
        const ojson o = ojson::parse(src, nullptr, false);
        if (!o.is_discarded() && o.is_object())
            for (auto it = o.begin(); it != o.end(); ++it) args[it.key()] = it.value().dump();
    }
    std::string s = "{\"name\":" + json(name).dump() + ",\"args\":{";
    bool first = true;
    for (const auto & kv : args) {
        if (!first) s += ',';
        first = false;
        s += json(kv.first).dump() + ":" + kv.second;
    }
    return s + "}}";
}

// ---- Mistral (tekken) tool calls: "[TOOL_CALLS]NAME[ARGS]{json}" per call ----
// JSON as the Mistral template's tojson writes it: ", " and ": " separators,
// keys in the given order, non-ASCII kept as is.
static std::string mistral_json(const nlohmann::ordered_json & j) {
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) s += ", ";
            first = false;
            s += nlohmann::ordered_json(it.key()).dump() + ": " + mistral_json(it.value());
        }
        return s + "}";
    }
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) s += (i ? ", " : "") + mistral_json(j[i]);
        return s + "]";
    }
    return j.dump();
}

// The declaration the template renders: {"type": "function", "function":
// {"name", "description", "parameters"}}, whatever else the client sent.
// Takes the tool in the client's key order (the request's json type sorts).
static std::string mistral_tool_spec(const nlohmann::ordered_json & o) {
    using ojson = nlohmann::ordered_json;
    const ojson & fn = o.contains("function") ? o["function"] : o;
    if (!fn.is_object() || !fn.contains("name")) throw std::runtime_error("a tool needs function.name");
    ojson spec;
    spec["name"] = fn["name"];
    spec["description"] = fn.contains("description") && fn["description"].is_string() ? fn["description"] : ojson("");
    spec["parameters"]  = fn.contains("parameters") && fn["parameters"].is_object() ? fn["parameters"] : ojson::object();
    ojson tool;
    tool["type"] = "function";
    tool["function"] = spec;
    return mistral_json(tool);
}

// A past call's arguments as the template writes them: a string verbatim,
// anything else through tojson.
static std::string mistral_call_args(const json & fn) {
    if (!fn.contains("arguments")) return "{}";
    const auto & a = fn["arguments"];
    if (a.is_string()) return a.get<std::string>();
    return mistral_json(nlohmann::ordered_json::parse(a.dump()));
}

// Each call is NAME[ARGS]{...}; the arguments go back to the client as the
// model wrote them (validated, not re-serialized), so a later request renders
// them byte for byte. The older "[TOOL_CALLS][{"name":..,"arguments":{..}}]"
// form is accepted too. Anything that does not parse is kept as content.
static std::string parse_tool_calls_mistral(const std::string & text, std::vector<ParsedToolCall> & calls) {
    static const std::string open = "[TOOL_CALLS]", args_tag = "[ARGS]";
    size_t scan = 0;
    const size_t think_end = text.rfind("</think>");
    if (think_end != std::string::npos) scan = think_end + 8;
    const size_t first = text.find(open, scan);
    if (first == std::string::npos) return text;
    std::string out = text.substr(0, first);
    std::vector<ParsedToolCall> got;
    bool ok = true;
    for (size_t pos = first; ok && pos != std::string::npos; ) {
        const size_t body = pos + open.size();
        const size_t next = text.find(open, body);
        std::string seg = text.substr(body, next == std::string::npos ? std::string::npos : next - body);
        while (!seg.empty() && std::isspace((unsigned char) seg.back())) seg.pop_back();
        pos = next;
        const size_t a = seg.find(args_tag);
        if (a != std::string::npos) {
            std::string name = seg.substr(0, a), args = seg.substr(a + args_tag.size());
            while (!name.empty() && std::isspace((unsigned char) name.back())) name.pop_back();
            while (!name.empty() && std::isspace((unsigned char) name.front())) name.erase(0, 1);
            const auto j = nlohmann::ordered_json::parse(args, nullptr, false);
            if (name.empty() || j.is_discarded() || !j.is_object()) { ok = false; break; }
            const size_t b = args.find_first_not_of(" \t\r\n");
            got.push_back({ name, args.substr(b) });
            continue;
        }
        const auto j = nlohmann::ordered_json::parse(seg, nullptr, false);   // older list form
        if (j.is_discarded() || !j.is_array() || j.empty()) { ok = false; break; }
        for (const auto & c : j) {
            if (!c.is_object() || !c.contains("name") || !c["name"].is_string()) { ok = false; break; }
            const auto ar = c.contains("arguments") ? c["arguments"] : nlohmann::ordered_json::object();
            got.push_back({ c["name"].get<std::string>(), ar.is_string() ? ar.get<std::string>() : ar.dump() });
        }
    }
    if (!ok) return text;
    for (auto & c : got) calls.push_back(std::move(c));
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

static std::string parse_tool_calls(const std::string & text, std::vector<ParsedToolCall> & calls,
                                    const std::map<std::string, int> * param_kind = nullptr,
                                    bool lfm2 = false, bool mistral = false) {
    if (lfm2) return parse_tool_calls_lfm2(text, calls);
    if (mistral) return parse_tool_calls_mistral(text, calls);
    size_t scan = 0;
    const size_t think_end = text.rfind("</think>");
    if (think_end != std::string::npos) scan = think_end + 8;

    std::string out = text.substr(0, scan);
    size_t pos = scan;
    while (true) {
        const size_t tc = text.find("<tool_call>", pos);
        if (tc == std::string::npos) { out += text.substr(pos); break; }
        const size_t tce = text.find("</tool_call>", tc);
        if (tce == std::string::npos) { out += text.substr(pos); break; }
        out += text.substr(pos, tc - pos);
        const std::string block = text.substr(tc, tce - tc);

        ParsedToolCall call;
        bool parsed = false;
        const size_t fn = block.find("<function=");
        if (fn != std::string::npos) {
            const size_t fe = block.find('>', fn);
            if (fe != std::string::npos) {
                call.name = block.substr(fn + 10, fe - fn - 10);
                json args = json::object();
                size_t pp = fe;
                while (true) {
                    const size_t ps = block.find("<parameter=", pp);
                    if (ps == std::string::npos) break;
                    const size_t pe = block.find('>', ps);
                    const size_t pc = block.find("</parameter>", ps);
                    if (pe == std::string::npos || pc == std::string::npos) break;
                    const std::string key = block.substr(ps + 11, pe - ps - 11);
                    std::string val = block.substr(pe + 1, pc - pe - 1);
                    // values are wrapped in newlines by the format
                    if (!val.empty() && val.front() == '\n') val.erase(0, 1);
                    if (!val.empty() && val.back() == '\n')  val.pop_back();
                    // schema-declared strings stay raw; otherwise non-string
                    // JSON values were serialized as JSON; try to recover
                    int kind = -1;
                    if (param_kind) {
                        const auto it = param_kind->find(call.name + '\x1f' + key);
                        if (it != param_kind->end()) kind = it->second;
                    }
                    json jv;
                    if (kind == 1) {
                        jv = val;
                    } else {
                        try {
                            jv = json::parse(val);
                            if (jv.is_string()) jv = val;   // quoted string stays raw
                        } catch (...) { jv = val; }
                    }
                    args[key] = jv;
                    pp = pc + 12;
                }
                call.arguments = args.dump();
                calls.push_back(std::move(call));
                parsed = true;
            }
        }
        if (!parsed) out += text.substr(tc, tce + 12 - tc);   // malformed: keep as content
        pos = tce + 12;
    }
    // trim trailing whitespace left by block removal
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

// Streaming holdback: bytes at the end of `s` that must not be emitted yet —
// the longest suffix that is a proper prefix of `marker`, plus any whitespace
// run immediately before it (so content doesn't end in the blank lines that
// precede a <tool_call> block).
static size_t marker_holdback(const std::string & s, const char * marker, size_t mlen) {
    size_t k = 0;
    const size_t maxk = std::min(s.size(), mlen - 1);
    for (size_t n = maxk; n > 0; --n)
        if (s.compare(s.size() - n, n, marker, n) == 0) { k = n; break; }
    size_t i = s.size() - k;
    while (i > 0 && (s[i-1] == '\n' || s[i-1] == ' ' || s[i-1] == '\t' || s[i-1] == '\r')) --i;
    return s.size() - i;
}

// Hold back a trailing incomplete UTF-8 sequence in `pend`: with byte-level
// BPE a multi-byte character can span tokens, and each SSE chunk must be
// valid UTF-8 on its own. Returns the emittable prefix of pend + piece.
static std::string utf8_clip(std::string & pend, std::string piece) {
    piece = pend + piece;
    pend.clear();
    size_t keep = piece.size();
    for (size_t i = 0; i < 4 && i < piece.size(); ++i) {
        const unsigned char c = (unsigned char) piece[piece.size() - 1 - i];
        if ((c & 0x80) == 0) break;                // ASCII: complete
        if ((c & 0xC0) == 0xC0) {                  // lead byte, i continuations after it
            const size_t need = (c & 0xF8) == 0xF0 ? 4 : (c & 0xF0) == 0xE0 ? 3 : 2;
            if (i + 1 < need) keep = piece.size() - 1 - i;   // incomplete
            break;
        }                                          // else continuation: scan back
    }
    if (keep < piece.size()) { pend = piece.substr(keep); piece.erase(keep); }
    return piece;
}

// Minimal self-contained chat UI (served at GET /). Talks to the server's own
// OpenAI-compatible /v1/chat/completions endpoint with streaming.
static const char * CHAT_HTML = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuestWend chat</title>
<style>
  :root { --bg:#0f1115; --panel:#171a21; --line:#262b36; --txt:#e6e8ee; --muted:#8b93a7; --accent:#5b8cff; }
  * { box-sizing:border-box; }
  body { margin:0; height:100vh; display:flex; flex-direction:column; background:var(--bg); color:var(--txt);
         font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif; }
  header { padding:10px 16px; border-bottom:1px solid var(--line); display:flex; align-items:center; gap:12px; }
  header b { font-weight:600; }
  header .model { color:var(--muted); font-size:13px; }
  header .spacer { flex:1; }
  header button, .ctl { background:var(--panel); color:var(--txt); border:1px solid var(--line);
         border-radius:8px; padding:6px 10px; font-size:13px; cursor:pointer; }
  header label { color:var(--muted); font-size:12px; display:flex; align-items:center; gap:6px; }
  header select { background:var(--bg); color:var(--txt); border:1px solid var(--line); border-radius:6px; padding:3px 6px; }
  header input[type=number] { width:64px; background:var(--bg); color:var(--txt); border:1px solid var(--line);
         border-radius:6px; padding:4px 6px; }
  #chat { flex:1; overflow-y:auto; padding:20px 0; }
  .wrap { max-width:780px; margin:0 auto; padding:0 16px; }
  .msg { display:flex; gap:12px; margin:14px 0; }
  .msg .who { width:30px; height:30px; border-radius:7px; flex:none; display:flex; align-items:center;
         justify-content:center; font-size:13px; font-weight:600; }
  .msg.user .who { background:#2a3550; color:#bcd0ff; }
  .msg.assistant .who { background:#23314a; color:#9fd6c0; }
  .msg .body { white-space:pre-wrap; word-wrap:break-word; padding-top:3px; }
  .msg .body.think { display:block; margin-bottom:8px; color:var(--muted); font-style:italic; }
  .stats { color:var(--muted); font-size:12px; margin-top:8px; font-variant-numeric:tabular-nums; }
  footer { border-top:1px solid var(--line); padding:12px 0 18px; }
  .inrow { max-width:780px; margin:0 auto; padding:0 16px; display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; resize:none; background:var(--panel); color:var(--txt); border:1px solid var(--line);
         border-radius:10px; padding:10px 12px; font:inherit; max-height:200px; }
  .send { background:var(--accent); color:#fff; border:none; border-radius:10px; padding:10px 18px;
         font-size:15px; cursor:pointer; }
  .send.stop { background:#b84a4a; }
  .attach { background:var(--panel); color:var(--txt); border:1px solid var(--line); border-radius:10px;
         padding:10px 12px; font-size:15px; cursor:pointer; }
  .hint { color:var(--muted); font-size:12px; text-align:center; margin-top:8px; }
  #thumbs { max-width:780px; margin:0 auto 6px; padding:0 16px; display:flex; gap:8px; }
  #thumbs img { height:56px; border-radius:8px; border:1px solid var(--line); cursor:pointer; }
  .msg .body img { max-height:160px; border-radius:8px; display:block; margin:4px 0; }
</style>
</head>
<body>
<header>
  <b>QuestWend</b><span class="model" id="model">…</span>
  <span class="spacer"></span>
  <label id="loopsLabel" style="display:none">loops <select id="loops"></select></label>
  <label>temp <input type="number" id="temp" value="0.7" step="0.1" min="0" max="2"></label>
  <label><input type="checkbox" id="think" checked> think</label>
  <button id="clear">Clear</button>
</header>
<div id="chat"><div class="wrap" id="list"></div></div>
<footer>
  <div id="thumbs"></div>
  <div class="inrow">
    <button class="attach" id="attach" title="attach image">&#128206;</button>
    <input type="file" id="file" accept="image/*" multiple style="display:none">
    <textarea id="input" rows="1" placeholder="Message…  (Enter to send, Shift+Enter for newline)"></textarea>
    <button class="send" id="send">Send</button>
  </div>
  <div class="hint">streams from /v1/chat/completions</div>
</footer>
<script>
const list = document.getElementById('list');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
let history = [];
let running = null;   // the AbortController of the reply being generated

fetch('/v1/models').then(r=>r.json()).then(j=>{
  const m = j.data && j.data[0];
  document.getElementById('model').textContent = (m && (m.display || m.id)) || '';
  if(m && m.loops && m.loops.max > 1){   // a looped model that can switch
    const sel = document.getElementById('loops');
    if(m.loops.auto) sel.add(new Option(`auto (think ${m.loops.default}, text 1)`, 0));
    for(let i=1; i<=m.loops.max; i++) sel.add(new Option(i, i, i===m.loops.default, i===m.loops.default));
    document.getElementById('loopsLabel').style.display = '';
  }
}).catch(()=>{});

function addMsg(role, text, imgs){
  const m = document.createElement('div'); m.className = 'msg ' + role;
  const who = document.createElement('div'); who.className = 'who'; who.textContent = role==='user'?'You':'AI';
  const body = document.createElement('div'); body.className = 'body';
  if(imgs) for(const u of imgs){ const im = document.createElement('img'); im.src = u; body.appendChild(im); }
  if(text) body.appendChild(document.createTextNode(text));
  m.appendChild(who); m.appendChild(body); list.appendChild(m);
  document.getElementById('chat').scrollTop = 1e9;
  return body;
}

// pending image attachments (data URIs)
let pendingImgs = [];
const thumbs = document.getElementById('thumbs');
const fileInput = document.getElementById('file');
document.getElementById('attach').addEventListener('click', ()=> fileInput.click());
fileInput.addEventListener('change', ()=>{
  for(const f of fileInput.files){
    const r = new FileReader();
    r.onload = ()=>{ pendingImgs.push(r.result); renderThumbs(); };
    r.readAsDataURL(f);
  }
  fileInput.value = '';
});
function renderThumbs(){
  thumbs.innerHTML = '';
  pendingImgs.forEach((u, i)=>{
    const im = document.createElement('img'); im.src = u; im.title = 'click to remove';
    im.addEventListener('click', ()=>{ pendingImgs.splice(i,1); renderThumbs(); });
    thumbs.appendChild(im);
  });
}
function autosize(){ input.style.height='auto'; input.style.height = Math.min(input.scrollHeight,200)+'px'; }
input.addEventListener('input', autosize);
input.addEventListener('keydown', e=>{ if(e.key==='Enter' && !e.shiftKey){ e.preventDefault(); send(); }});
sendBtn.addEventListener('click', e=>{
  if(!running) send();
  else if(e.detail < 2) stop();   // the second click of a double click on Send is no Stop
});
document.addEventListener('keydown', e=>{ if(e.key==='Escape' && !e.isComposing) stop(); });
document.getElementById('clear').addEventListener('click', ()=>{ stop(); history=[]; list.innerHTML=''; });
function stop(){ if(running) running.abort(); }   // the server ends the generation when the stream closes
function setRunning(ctrl){
  running = ctrl;
  sendBtn.textContent = ctrl ? 'Stop' : 'Send';
  sendBtn.title = ctrl ? 'stop generating (Esc)' : '';
  sendBtn.classList.toggle('stop', !!ctrl);
}

async function send(){
  const text = input.value.trim();
  if((!text && !pendingImgs.length) || running) return;
  const ctrl = new AbortController();
  const msgs = history;   // Clear starts another array; this reply belongs to this one
  setRunning(ctrl);
  let content = text;
  if(pendingImgs.length){
    content = pendingImgs.map(u=>({type:'image_url', image_url:{url:u}}));
    if(text) content.push({type:'text', text});
  }
  msgs.push({role:'user', content});
  addMsg('user', text, pendingImgs);
  pendingImgs = []; renderThumbs();
  input.value=''; autosize();
  const body = addMsg('assistant', '');
  let acc = '', accR = '';
  let timings = null;
  try {
    const resp = await fetch('/v1/chat/completions', {
      method:'POST', headers:{'Content-Type':'application/json'}, signal: ctrl.signal,
      body: JSON.stringify({
        messages: msgs, stream: true,
        temperature: parseFloat(document.getElementById('temp').value)||0,
        // no max_tokens: the server generates until the context runs out
        loops: document.getElementById('loops').value === '' ? undefined : parseInt(document.getElementById('loops').value),
        reasoning: document.getElementById('think').checked
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while(true){
      const {value, done} = await reader.read();
      if(done) break;
      buf += dec.decode(value, {stream:true});
      let idx;
      while((idx = buf.indexOf('\n\n')) >= 0){
        const ev = buf.slice(0, idx); buf = buf.slice(idx+2);
        const line = ev.replace(/^data:\s*/, '');
        if(line === '[DONE]') continue;
        try {
          const j = JSON.parse(line);
          if(j.timings) timings = j.timings;
          const d = j.choices && j.choices[0] && j.choices[0].delta;
          let upd = false;
          if(d && d.reasoning_content){ accR += d.reasoning_content; upd = true; }
          if(d && d.content){ acc += d.content; upd = true; }
          if(upd){ renderAssistant(body, acc, accR); document.getElementById('chat').scrollTop = 1e9; }
        } catch(e){}
      }
    }
  } catch(e){
    if(!ctrl.signal.aborted){ acc += '\n[error: '+e+']'; renderAssistant(body, acc, accR); }
  }
  const stopped = ctrl.signal.aborted;
  if(timings) showStats(body, timings);
  else if(stopped) addNote(body, 'stopped');
  if(!stopped || acc || accR){   // a stopped reply keeps what it had; none, if it had nothing
    const amsg = {role:'assistant', content:acc};
    if(accR) amsg.reasoning_content = accR;   // echo reasoning -> prefix cache hit
    msgs.push(amsg);
  }
  setRunning(null); input.focus();
}
// dim the reasoning span. Reasoning arrives via reasoning_content deltas
// (thinkExt); the inline </think> parsing is kept for non-streaming replies.
function renderAssistant(el, txt, thinkExt){
  el.innerHTML = '';
  let think = thinkExt || null, answer = txt;
  const close = txt.indexOf('</think>');
  if(think === null && close >= 0){
    think  = txt.slice(0, close).replace(/^\s*<think>/, '');
    answer = txt.slice(close + 8);
  } else if(think === null && /^\s*<think>/.test(txt)){
    think = txt.replace(/^\s*<think>/, ''); answer = '';
  }
  if(think !== null && think.trim().length){
    const t = document.createElement('span'); t.className = 'body think';
    t.textContent = think.replace(/^\n+/, '').trimEnd(); el.appendChild(t);
  }
  if(answer.length){
    el.appendChild(document.createTextNode(answer.replace(/^\n+/, '')));
  }
}
function addNote(el, text){
  const n = document.createElement('div'); n.className = 'stats'; n.textContent = text;
  el.appendChild(n);
}
function showStats(el, t){
  const s = document.createElement('div'); s.className = 'stats';
  const f = (x)=> (x||0).toFixed(1);
  const cached = t.cached_tokens ? `, ${t.cached_tokens} cached` : '';
  s.textContent = (t.loops ? (t.answer_loops && t.answer_loops !== t.loops ? `${t.loops}→${t.answer_loops} loops · ` : `${t.loops} loops · `) : '') + `TTFT ${Math.round(t.ttft_ms||0)} ms · prefill ${f(t.prefill_tps)} tok/s `
    + `(${t.prompt_tokens} in${cached}) · gen ${f(t.gen_tps)} tok/s · ${t.completion_tokens} out`;
  el.appendChild(s);
  document.getElementById('chat').scrollTop = 1e9;
}
</script>
</body>
</html>
)HTML";

int main(int argc, char ** argv) {
    CommonOptions opt;      // -m, --n-ctx, GPU/offload, ... (core/args.h)
    int  port  = 8080;
    std::string host = "127.0.0.1";
    bool no_mmproj = false;
    int  cache_slots = 0;
    std::string cache_slots_dir;
    int  time_slice = 64;   // generation tokens per turn when requests contend
    int  max_loops = -1;    // loops a request may ask for (-1 = auto: 6 for a varying-loop model)
                            // (needs --cache-slots to park state; 0 = back-to-back)
    bool want_help = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--no-mmproj")        no_mmproj = true;
        else if (a == "--cache-slots" && i + 1 < argc) cache_slots = std::stoi(argv[++i]);
        else if (a == "--cache-slots-dir" && i + 1 < argc) cache_slots_dir = argv[++i];
        else if (a == "--time-slice" && i + 1 < argc) time_slice = std::stoi(argv[++i]);
        else if (a == "--max-loops" && i + 1 < argc) {
            max_loops = atoi(argv[++i]);
            if (max_loops < 1 || max_loops > 8) { fprintf(stderr, "error: --max-loops takes 1..8\n"); return 1; }
        }
        else if (a == "--heartbeat" && i + 1 < argc) set_knob("QWEN_HEARTBEAT", argv[++i]);
        else if (a == "--pf-chunk" && i + 1 < argc)  set_knob("QWEN_PF_CHUNK", argv[++i]);
        else if (a == "-h" || a == "--help") want_help = true;
        else {
            const ArgResult r = parse_common_arg(argc, argv, i, opt);
            if (r == ArgResult::Error) return 1;
            // unknown flag, or a known flag missing its value (e.g. a typo like
            // --time-clice): fail loudly instead of silently ignoring it
            if (r == ArgResult::Unknown) {
                fprintf(stderr, "error: unknown or malformed argument: %s\n"
                                "run with --help to see usage\n", a.c_str());
                return 1;
            }
        }
    }
    if (!want_help && !validate_common_options(opt)) return 1;
    if (!cache_slots_dir.empty() && cache_slots <= 0) cache_slots = 4;   // dir implies slots

    // Mirrors of the common options the request handlers below capture by value.
    const std::string & model_path = opt.model_path;
    const bool  force_cpu              = opt.force_cpu;
    const bool  use_mtp                = opt.use_mtp;
    const int   n_draft                = opt.n_draft;
    const bool  reasoning_default      = opt.reasoning;
    const float repeat_penalty_default = opt.repeat_penalty;   // when the request sends none
    std::string mmproj_path            = opt.mmproj_path;      // may be auto-discovered below
    int         n_ctx                  = opt.n_ctx;            // 0 = the model's trained length

    if (want_help || model_path.empty()) {
        // --help goes to stdout and succeeds; a missing -m is an error
        FILE * out = want_help ? stdout : stderr;
        fprintf(out,
            "usage: %s -m <model.gguf> [options]\n"
            "server:\n"
            "  --port <N>          listen port (default 8080)\n"
            "  --host <addr>       bind address (default 127.0.0.1)\n"
            "  --no-mmproj         disable image input even if an mmproj file is present\n"
            "  --max-loops <N>     looped models: the most a request's \"loops\" may ask for; KV room is\n"
            "                      kept for it (default: 6 if trained for varying loops, else --loops)\n"
            "  --cache-slots <N>   extra prompt-cache slots for interleaved conversations (default 0)\n"
            "  --cache-slots-dir <dir>  store the slots on disk instead of RAM (persists across restarts)\n"
            "  --time-slice <N>    interleave concurrent streaming requests every N generated tokens\n"
            "                      (default 64; takes effect with --cache-slots; 0 = run back-to-back)\n"
            "  --heartbeat <on|off>  SSE keepalive chunks while queued / between prefill chunks (default on)\n"
            "  --pf-chunk <N>      server prefill slice (disconnect-abort granularity, default 4096)\n"
            "  -h, --help          show this help and exit\n", argv[0]);
        // --reasoning and --repeat-penalty are per-request overrides here
        // ("reasoning" / "repeat_penalty" in the body); the flags set the default.
        print_common_help(out);
        return want_help ? 0 : 1;
    }

    std::unique_ptr<Model> model;
    std::unique_ptr<Tokenizer> tok;
    std::unique_ptr<Runtime> rt;
    ggml_backend_t vis_backend = nullptr;
    std::unique_ptr<VisionEncoder> venc;
    std::mutex vis_mtx;   // the encoder graph is single-threaded
    try {
        model = Model::load(model_path, opt.mtp_path.empty() ? (opt.use_mtp ? "auto" : "") : opt.mtp_path);
        tok   = std::make_unique<Tokenizer>(model->vocab());

        // Context length defaults to what the model was trained for. The KV
        // cache is sized from it, so a very long context costs memory that the
        // expert pool would otherwise use -- pass --n-ctx to cap it if the
        // allocation does not fit.
        if (n_ctx <= 0) {
            n_ctx = (int) model->hparams().n_ctx_train;
            fprintf(stderr, "context: %d tokens (model's trained length; --n-ctx to change)\n", n_ctx);
        }

        // ---- vision tower (image input): explicit --mmproj or auto-discovery ----
        // Loaded BEFORE the runtime so its GPU footprint can be subtracted from
        // the expert-cache budget: a maxed-out --vram-budget sized for text-only
        // would otherwise exceed the backend memory limit once the tower is
        // added on top (Metal: kIOGPUCommandBufferCallbackErrorOutOfMemory).
        if (!no_mmproj) {
            if (mmproj_path.empty()) {
                std::string dir = model_path;
                const size_t sl = dir.find_last_of("/\\");
                dir = sl == std::string::npos ? "." : dir.substr(0, sl);
                try {
                    for (const auto & e : std::filesystem::directory_iterator(dir)) {
                        const std::string fn = e.path().filename().string();
                        if (fn.rfind("mmproj", 0) == 0 && fn.size() > 5 &&
                            fn.substr(fn.size() - 5) == ".gguf") {
                            mmproj_path = e.path().string();
                            break;
                        }
                    }
                } catch (...) {}
            }
            if (!mmproj_path.empty()) {
                try {
                    if (!force_cpu)
                        for (ggml_backend_dev_t d : gpu_devices())
                            if ((vis_backend = ggml_backend_dev_init(d, nullptr))) break;
                    if (!vis_backend) vis_backend = ggml_backend_cpu_init();
                    venc = VisionEncoder::load(mmproj_path, vis_backend);
                    if (venc->n_embd() != (int) model->hparams().n_embd) {
                        fprintf(stderr, "mmproj: projection dim mismatch, disabling image input\n");
                        venc.reset();
                    } else {
                        fprintf(stderr, "image input: ON (%s)\n", mmproj_path.c_str());
                    }
                } catch (const std::exception & e) {
                    fprintf(stderr, "mmproj load failed (%s), image input disabled\n", e.what());
                    venc.reset();
                }
            }
            if (venc) reserve_vision_tower_vram(opt, venc->gpu_bytes());
        }

        opt.n_ctx = n_ctx;   // resolved above from the model's trained length
        RuntimeConfig cfg;
        if (!apply_common_options(opt, cfg)) return 1;
        cfg.cache_profile_save = false;   // server only reads the profile, never overwrites it
        if (max_loops < 0) max_loops = model->hparams().ink.varying && !use_mtp ? 6 : 0;   // DSpark wants a fixed count
        cfg.max_loops = max_loops;
        rt = std::make_unique<Runtime>(*model, cfg);
    } catch (const std::exception & e) {
        fprintf(stderr, "load error: %s\n", e.what());
        return 1;
    }

    // MTP self-speculative decode is active only if requested AND the model has a
    // nextn block; otherwise fall back to plain decoding.
    const bool mtp = use_mtp && rt->has_mtp();
    if (use_mtp && !rt->has_mtp())
        fprintf(stderr, "warning: --mtp requested but model has no nextn block; using plain decode\n");
    if (mtp) fprintf(stderr, "MTP self-speculative decode ON (draft=%d%s)\n", n_draft,
                     rt->set_mtp_sampler(nullptr) ? ""
                                                  : "; greedy only - request sampling parameters are ignored");

    // /v1/models id: the model name (general.name) so clients identify the
    // actual model, not the architecture; fall back to "questwend:<arch>".
    const std::string model_id = !model->hparams().general_name.empty()
        ? model->hparams().general_name
        : "questwend:" + std::string(arch_name(model->hparams().arch));

    // Build a human-readable display name: "Qwen3-30B-A3B Q8_0(qwen3)"
    auto ftype_label = [](uint32_t ft) -> const char * {
        // llama_ftype, which is what GGUF general.file_type stores -- NOT
        // ggml_ftype, whose values diverge from 10 onwards. Two of these were
        // once missing (Q2_K_S and IQ3_XS), which shifted everything above them
        // by two and made an IQ1_S model announce itself as IQ3_S. Gaps in the
        // numbering are ftypes that were removed from the format.
        switch (ft) {
            case  0: return "F32";      case  1: return "F16";
            case  2: return "Q4_0";     case  3: return "Q4_1";
            case  7: return "Q8_0";     case  8: return "Q5_0";
            case  9: return "Q5_1";     case 10: return "Q2_K";
            case 11: return "Q3_K_S";   case 12: return "Q3_K_M";
            case 13: return "Q3_K_L";   case 14: return "Q4_K_S";
            case 15: return "Q4_K_M";   case 16: return "Q5_K_S";
            case 17: return "Q5_K_M";   case 18: return "Q6_K";
            case 19: return "IQ2_XXS";  case 20: return "IQ2_XS";
            case 21: return "Q2_K_S";   case 22: return "IQ3_XS";
            case 23: return "IQ3_XXS";  case 24: return "IQ1_S";
            case 25: return "IQ4_NL";   case 26: return "IQ3_S";
            case 27: return "IQ3_M";    case 28: return "IQ2_S";
            case 29: return "IQ2_M";    case 30: return "IQ4_XS";
            case 31: return "IQ1_M";    case 32: return "BF16";
            case 36: return "TQ1_0";    case 37: return "TQ2_0";
            case 38: return "MXFP4_MOE"; case 39: return "NVFP4";
            case 40: return "Q1_0";     case 41: return "Q2_0";
            case 1024: return "";       // GUESSED: the file did not say
            default: return "";
        }
    };
    // read here once: requests switch the count while other threads serve /v1/models
    const int  loops_default = rt->loops();
    const int  loops_max     = rt->max_loops();
    const bool loops_switch  = loops_max > 1;
    const bool loops_auto_ok = loops_switch && loops_default > 1;
    // After an auto reply the live state runs at fewer passes than it thought
    // at (mixed_think). The next request at that count switches back and keeps
    // the KV: the reply's tokens then lack the skipped passes' KV, which did
    // not change the next turn's answers (6/6 two-turn chats on varloop
    // IQ4_NL matched a clean 3-pass prefill of the same history).
    int mixed_think = 0;
    const int32_t content_tok = tok->token_to_id("<|content_text|>");
    const std::string model_display = [&]() {
        const auto & hp = model->hparams();
        const char * ft = ftype_label(hp.file_type);
        std::string d;
        if (!hp.general_name.empty()) d = hp.general_name;
        if (ft && *ft) { if (!d.empty()) d += ' '; d += ft; }
        d += '('; d += hp.arch_file; d += ')';
        if (!loops_switch && hp.ink.n_pass != hp.ink.n_pass_file) d += " loops=" + std::to_string(hp.ink.n_pass);
        return d;
    }();
    const int32_t eos    = model->vocab().eos_id;
    const int32_t im_end = tok->token_to_id("<|im_end|>");
    const ChatFormat cfmt = chat_format(*tok);   // Qwen XML or lfm2 call-list markup
    auto is_stop = [&](int32_t t){ return t == eos || (im_end >= 0 && t == im_end); };

    TicketLock tlock;          // runtime is single-threaded + stateful (FIFO queue)
    uint64_t live_owner = 0;   // request id owning the live state (0 = none); guarded by tlock
    std::atomic<uint64_t> sid_gen{1};
    if (cache_slots > 0 && (model->hparams().arch == Arch::INKLING2 || model->hparams().arch == Arch::NEMOCHONK)) {
        fprintf(stderr, "warning: --cache-slots is not supported on %s (its state cannot be saved); ignored\n",
                arch_name(model->hparams().arch));
        cache_slots = 0;
        cache_slots_dir.clear();
    }
    if (time_slice > 0 && cache_slots <= 0)
        fprintf(stderr, "warning: --time-slice without --cache-slots: a preempted request"
                        " re-prefills its whole context on resume\n");

    // prefill progress: the offload (SSD/RAM-tier) prefill runs in chunks and
    // reports (done,total); throttle the log line to one per ~10s.
    // The runtime callback's (done,total) is per decode() call, which is too
    // local when the server itself chunks prefill (time-slicing): report
    // progress against the whole prefill instead. Each request owns its own
    // counters (Prog); `cur_prog` points at the request currently holding the
    // runtime, so interleaved requests never mix their numbers.
    using lclk = std::chrono::steady_clock;
    struct Prog {
        std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point last  = std::chrono::steady_clock::now();
        int  base = 0;      // tokens prefilled by earlier server chunks
        int  total = 0;     // full tail tokens of this request
        bool shown = false; // any progress line shown for this request
    };
    auto cur_prog = std::make_shared<std::shared_ptr<Prog>>();
    rt->set_progress_cb([cur_prog](int done, int total) {
        const std::shared_ptr<Prog> p = *cur_prog;
        if (!p) return;
        const int gtot  = p->total > 0 ? p->total : total;
        const int gdone = p->base + done;
        const auto now = lclk::now();
        auto emit = [&] {
            const double el = std::chrono::duration<double>(now - p->start).count();
            fprintf(stderr, "  [%s] prefill %d/%d (%.0f%%) %.0f tok/s\n",
                    clock_hms().c_str(), gdone, gtot, 100.0 * gdone / gtot,
                    el > 0 ? gdone / el : 0.0);
            p->last = now;
        };
        if (gdone >= gtot) {
            // a long prefill finishing between ticks would otherwise stall the
            // log at e.g. 93%; emit a closing 100% line (only if we ever showed
            // progress, so short prefills stay quiet)
            if (p->shown) { emit(); p->shown = false; }
        } else if (now - p->last >= std::chrono::seconds(10)) {
            emit();
            p->shown = true;
        }
    });

    // ---- single-slot prompt prefix cache (guarded by infer_mtx) ----
    // The runtime keeps the KV cache / GDN state of the previous request. If
    // the new prompt's tokens start with exactly rt->kv_tokens(), skip
    // re-prefilling them and decode only the tail. Image spans inside the
    // reused prefix must hold the same image as last time (byte hash); a span
    // straddling the reuse boundary forces a full reset.
    struct ImgSpan { int first; int count; uint64_t hash; };
    auto kv_imgs = std::make_shared<std::vector<ImgSpan>>();   // image spans behind the live state

    // Longest-coverage match of `prompt` against a cached token list. Returns
    // the prompt index n (> 0) whose prefix [0, n) covers ALL cached tokens,
    // or -1. Token ids can diverge while the text is identical (the model may
    // emit a non-canonical BPE split, e.g. " "+" " where re-tokenization gives
    // "  "), so a token-id mismatch falls back to text-level alignment with
    // the seam on a prompt-token boundary.
    auto match_cov = [&tok](const std::vector<int32_t> & kv, const std::vector<ImgSpan> & kimgs,
                            const std::vector<int32_t> & prompt, const std::vector<ImgSpan> & spans,
                            const char * dbg_tag) -> int {
        if (kv.empty() || prompt.empty()) return -1;
        size_t n = 0;
        const size_t lim = std::min(kv.size(), prompt.size() - 1);   // keep >= 1 tail token
        while (n < lim && kv[n] == prompt[n]) ++n;
        bool covered = n == kv.size();
        if (n > 0 && !covered) {
            std::string skv, sp;
            for (size_t i = n; i < kv.size(); ++i) skv += tok->decode(kv[i]);
            size_t j = n;
            while (j < prompt.size() - 1 && sp.size() < skv.size()) sp += tok->decode(prompt[j++]);
            if (sp == skv) { n = j; covered = true; }   // prompt[0..j) covers all of kv
        }
        if (!covered || n == 0) {
            if (dbg_tag && getenv("QWEN_CACHE_DEBUG"))
                fprintf(stderr, "prefix cache [%s]: matched %zu of kv=%zu prompt=%zu (kv=%d '%s' prompt=%d '%s')\n",
                        dbg_tag, n, kv.size(), prompt.size(),
                        n < kv.size() ? kv[n] : -1,
                        (n < kv.size() ? tok->decode(kv[n]) : "<end>").c_str(),
                        n < prompt.size() ? prompt[n] : -1,
                        (n < prompt.size() ? tok->decode(prompt[n]) : "<end>").c_str());
            return -1;
        }
        for (const auto & s : spans)            // image span straddling the boundary
            if (s.first < (int) n && s.first + s.count > (int) n) return -1;
        std::vector<const ImgSpan *> in;        // images inside the prefix must be unchanged
        for (const auto & s : spans) if (s.first + s.count <= (int) n) in.push_back(&s);
        if (in.size() != kimgs.size()) return -1;
        for (size_t i = 0; i < in.size(); ++i)
            if (in[i]->first != kimgs[i].first || in[i]->count != kimgs[i].count ||
                in[i]->hash != kimgs[i].hash) return -1;
        return (int) n;
    };

    // ---- snapshot slots (RAM or SSD): park evicted states for later reuse ----
    struct Slot {
        std::vector<int32_t> toks;     // tokens of the saved state (match key)
        std::vector<ImgSpan> imgs;
        uint64_t stamp = 0;            // LRU
        std::vector<uint8_t> blob;     // RAM mode
        std::string path;              // SSD mode (file with meta header + state)
    };
    std::vector<Slot> slots((size_t) std::max(0, cache_slots));
    uint64_t slot_clock = 0;
    int live_origin = -1;              // slot the live state was loaded from / saved to
    const bool slots_ssd = !cache_slots_dir.empty();
    static const uint32_t SLOT_MAGIC = 0x314C5351;   // "QSL1"

    if (slots_ssd && !slots.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cache_slots_dir, ec);
        // restore slot metadata from a previous run (state blobs stay on disk
        // and are validated by the runtime header when actually loaded)
        for (size_t i = 0; i < slots.size(); ++i) {
            slots[i].path = cache_slots_dir + "/slot-" + std::to_string(i) + ".bin";
            FILE * f = fopen(slots[i].path.c_str(), "rb");
            if (!f) continue;
            uint32_t magic = 0, n_toks = 0, n_imgs = 0;
            bool ok = fread(&magic, 4, 1, f) == 1 && magic == SLOT_MAGIC &&
                      fread(&n_toks, 4, 1, f) == 1 && fread(&n_imgs, 4, 1, f) == 1 &&
                      n_toks < 10u * 1024 * 1024 && n_imgs < 4096;
            if (ok) {
                slots[i].toks.resize(n_toks);
                slots[i].imgs.resize(n_imgs);
                ok = (n_toks == 0 || fread(slots[i].toks.data(), sizeof(int32_t), n_toks, f) == n_toks) &&
                     (n_imgs == 0 || fread(slots[i].imgs.data(), sizeof(ImgSpan), n_imgs, f) == n_imgs);
            }
            fclose(f);
            if (!ok) { slots[i].toks.clear(); slots[i].imgs.clear(); continue; }
            slots[i].stamp = ++slot_clock;
        }
        size_t restored = 0;
        for (const auto & s : slots) restored += !s.toks.empty();
        if (restored) fprintf(stderr, "prefix cache: restored %zu slot(s) from %s\n",
                              restored, cache_slots_dir.c_str());
    }

    // park the live state into a slot (its origin slot, or the LRU one, never
    // `avoid`). No-op if the live state is empty or unchanged since loading.
    auto save_live = [&](int avoid) {
        const auto & lt = rt->kv_tokens();
        if (lt.empty() || slots.empty()) return;
        int s = live_origin;
        if (s < 0 || s == avoid) {
            s = -1;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < (int) slots.size(); ++i) {
                if (i == avoid) continue;
                if (slots[i].toks.empty()) { s = i; break; }
                if (slots[i].stamp < oldest) { oldest = slots[i].stamp; s = i; }
            }
            if (s < 0) return;
        }
        if (live_origin == s && slots[s].toks.size() == lt.size()) {
            slots[s].stamp = ++slot_clock;     // unchanged since load
            return;
        }
        Slot & sl = slots[s];
        sl.toks = lt;
        sl.imgs = *kv_imgs;
        sl.stamp = ++slot_clock;
        if (slots_ssd) {
            FILE * f = fopen(sl.path.c_str(), "wb");
            bool ok = f != nullptr;
            if (ok) {
                const uint32_t n_toks = (uint32_t) sl.toks.size(), n_imgs = (uint32_t) sl.imgs.size();
                ok = fwrite(&SLOT_MAGIC, 4, 1, f) == 1 && fwrite(&n_toks, 4, 1, f) == 1 &&
                     fwrite(&n_imgs, 4, 1, f) == 1 &&
                     (n_toks == 0 || fwrite(sl.toks.data(), sizeof(int32_t), n_toks, f) == n_toks) &&
                     (n_imgs == 0 || fwrite(sl.imgs.data(), sizeof(ImgSpan), n_imgs, f) == n_imgs);
                if (ok) {
                    try { rt->save_state([&](const void * p, size_t n) {
                              if (fwrite(p, 1, n, f) != n) throw std::runtime_error("short write"); });
                    } catch (const std::exception & e) {
                        fprintf(stderr, "prefix cache: slot %d save failed (%s)\n", s, e.what());
                        ok = false;
                    }
                }
                fclose(f);
            }
            if (!ok) { remove(sl.path.c_str()); sl.toks.clear(); sl.imgs.clear(); }
        } else {
            sl.blob.clear();
            sl.blob.reserve(rt->state_bytes());
            rt->save_state([&](const void * p, size_t n) {
                const uint8_t * b = (const uint8_t *) p;
                sl.blob.insert(sl.blob.end(), b, b + n);
            });
        }
    };

    // restore a slot into the runtime; on failure the slot is dropped and the
    // runtime is reset. Returns success.
    auto load_slot = [&](int s) -> bool {
        Slot & sl = slots[s];
        try {
            if (slots_ssd) {
                FILE * f = fopen(sl.path.c_str(), "rb");
                if (!f) throw std::runtime_error("slot file missing");
                const long skip = 12 + (long) (sl.toks.size() * sizeof(int32_t))
                                     + (long) (sl.imgs.size() * sizeof(ImgSpan));
                if (fseek(f, skip, SEEK_SET) != 0) { fclose(f); throw std::runtime_error("seek failed"); }
                try { rt->load_state([&](void * p, size_t n) {
                          if (fread(p, 1, n, f) != n) throw std::runtime_error("short read"); });
                } catch (...) { fclose(f); throw; }
                fclose(f);
            } else {
                size_t off = 0;
                rt->load_state([&](void * p, size_t n) {
                    if (off + n > sl.blob.size()) throw std::runtime_error("short blob");
                    memcpy(p, sl.blob.data() + off, n);
                    off += n;
                });
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "prefix cache: slot %d load failed (%s), dropping it\n", s, e.what());
            if (slots_ssd) remove(sl.path.c_str());
            sl.toks.clear(); sl.imgs.clear(); sl.blob.clear(); sl.blob.shrink_to_fit();
            rt->reset();
            return false;
        }
        *kv_imgs = sl.imgs;
        sl.stamp = ++slot_clock;
        return true;
    };

    // auto: from the reply's text on, fewer passes (the lock is held)
    auto switch_answer = [&](int n) {
        mixed_think = rt->loops();
        if (!rt->set_loops_keep(n)) throw std::runtime_error("cannot switch to " + std::to_string(n) + " loops");
    };

    auto prepare_prompt = [&](int loops, std::vector<int32_t> & prompt,
                              std::vector<Runtime::EmbdOverride> & ovr,
                              std::vector<ImgSpan> spans, uint64_t owner,
                              const std::shared_ptr<Prog> & prog,
                              lclk::time_point t_recv) -> int {
        const int n_full = (int) prompt.size();
        const bool has_img = !spans.empty();
        if (mixed_think > 0) {
            const int think = mixed_think;
            mixed_think = 0;
            if (loops != think || !rt->set_loops_keep(think)) {   // another count: start clean
                rt->reset(); kv_imgs->clear(); live_origin = -1;
            }
        }
        if (loops > 0 && loops != rt->loops()) {
            // under the lock, before anything is matched: the switch empties the KV
            const int was = rt->loops();
            if (!rt->set_loops(loops)) throw std::runtime_error("cannot switch to " + std::to_string(loops) + " loops");
            kv_imgs->clear();
            live_origin = -1;
            fprintf(stderr, "[%s] loops %d -> %d\n", clock_hms().c_str(), was, loops);
        }
        int n = match_cov(rt->kv_tokens(), *kv_imgs, prompt, spans, "live");
        const char * src = "live";
        // mid-prompt divergence (e.g. the client rewrote the previous turn,
        // dropping its reasoning): a prompt checkpoint at or before the
        // divergence point lets the live state rewind instead of resetting.
        // Text-only lineages only — images make positions ambiguous.
        int rew = -1;
        if (n < 0 && kv_imgs->empty() && spans.empty()) {
            const auto & kv = rt->kv_tokens();
            size_t d = 0;
            const size_t lim = std::min(kv.size(), prompt.size() - 1);
            while (d < lim && kv[d] == prompt[d]) ++d;
            if (d > 0) rew = rt->best_ckpt((int) d);
        }
        if (n < 0 && !slots.empty()) {
            int best = -1, bcov = -1;
            for (int i = 0; i < (int) slots.size(); ++i) {
                if (slots[i].toks.empty()) continue;
                const int c = match_cov(slots[i].toks, slots[i].imgs, prompt, spans, nullptr);
                if (c > bcov) { bcov = c; best = i; }
            }
            if (best >= 0 && bcov > rew) {     // a fully-covering slot beats a rewind
                save_live(best);               // park the live state before overwriting it
                if (load_slot(best)) { n = bcov; live_origin = best; src = "slot"; rew = -1; }
            } else if (rew <= 0) {
                save_live(-1);                 // about to reset: park the live state
            }
        }
        if (n < 0 && rew > 0) {
            const int r = rt->rewind_to(rew);
            if (r > 0) { n = r; src = "rewind"; }
        }
        if (n < 0) { rt->reset(); live_origin = -1; n = 0; }
        if (n > 0) {
            prompt.erase(prompt.begin(), prompt.begin() + n);
            std::vector<Runtime::EmbdOverride> tail;
            for (const auto & o : ovr)
                if (o.first >= (int) n) tail.push_back({ o.first - (int) n, o.count, o.data });
            ovr = std::move(tail);
        }
        *kv_imgs = std::move(spans);
        live_owner = owner;
        // request start: time, prompt size, KV reuse, image flag, prefill size
        fprintf(stderr, "[%s] req: %d tok%s, KV reuse %d (%s), prefill %d%s\n",
                clock_hms().c_str(), n_full, has_img ? " +img" : "",
                n, n > 0 ? src : "none", (int) prompt.size(),
                rt->has_expert_cache() ? "" : " (resident)");
        // a request that sat in the queue gets an explicit 0% marker, so the
        // gap between its recv: line and the actual prefill start is visible
        if (!prompt.empty() && lclk::now() - t_recv > std::chrono::seconds(1))
            fprintf(stderr, "  [%s] prefill 0/%d (0%%)\n", clock_hms().c_str(), (int) prompt.size());
        prog->start = prog->last = lclk::now();
        prog->total = (int) prompt.size();   // full tail to prefill (overall progress)
        prog->base  = 0;
        prog->shown = false;
        *cur_prog   = prog;
        return n;
    };

    // Heartbeat on/off (--heartbeat off / QWEN_HEARTBEAT=0): A/B switch.
    // Off restores the pre-heartbeat behavior exactly — blocking lock waits
    // and no bytes written between prefill chunks (disconnects are then only
    // noticed via is_writable, and byte-silent waits may hit client timeouts).
    const bool hb_on = [] {
        const char * c = getenv("QWEN_HEARTBEAT");
        return !(c && (strcmp(c, "0") == 0 || strcmp(c, "off") == 0));
    }();
    if (!hb_on) fprintf(stderr, "heartbeat: OFF (QWEN_HEARTBEAT)\n");

    // Can the runtime be handed to a waiting request? Without cache slots the
    // evicted state cannot be parked, and the switch costs a full re-prefill
    // on BOTH sides every slice (observed as catastrophic slowdown with
    // concurrent requests, issue #2) — run back-to-back instead.
    auto yieldable = [&]() -> bool {
        if (!tlock.contended()) return false;
        if (!slots.empty()) return true;
        static std::atomic<bool> once{false};
        if (!once.exchange(true))
            fprintf(stderr, "note: request queued mid-run; without --cache-slots there is "
                            "nowhere to park the live state, so requests run back-to-back\n");
        return false;
    };

    // completion log: prefill/decode tok/s, output tokens, expert hit-rate
    // delta since this request's prefill (c0 snapshot taken at prefill start).
    auto log_done = [&rt](int n_prompt, int n_cached, int gen,
                          double prefill_ms, double gen_ms, Runtime::CacheStats c0) {
        std::string hit;
        if (rt->has_expert_cache()) {
            const auto c = rt->cache_stats();
            const uint64_t h = c.hits - c0.hits, m = c.misses - c0.misses, tot = h + m;
            char b[64];
            std::snprintf(b, sizeof(b), ", expert hit %.1f%% (%llu/%llu)",
                          tot ? 100.0 * h / tot : 0.0,
                          (unsigned long long) h, (unsigned long long) tot);
            hit = b;
        }
        const int pf = n_prompt - n_cached;
        fprintf(stderr, "[%s] done: prefill %.0f tok/s (%d tok), gen %.1f tok/s (%d tok)%s\n",
                clock_hms().c_str(),
                prefill_ms > 0 ? pf * 1000.0 / prefill_ms : 0.0, pf,
                gen_ms > 0 ? gen * 1000.0 / gen_ms : 0.0, gen, hit.c_str());
    };

    // re-attach a time-sliced request to the runtime after a pause: continue
    // if the live state is still ours, else restore our parked slot, else
    // (slot got evicted) rebuild the exact state by re-prefilling our token
    // snapshot. Returns false only when the state is unrecoverable (images:
    // the embedding overrides are gone, a re-prefill would be wrong).
    auto ensure_state = [&](uint64_t owner, const std::vector<int32_t> & my_toks,
                            const std::vector<ImgSpan> & my_imgs,
                            bool had_images, bool & need_reprefill) -> bool {
        need_reprefill = false;
        if (live_owner == owner) return true;
        int s = -1;
        for (int i = 0; i < (int) slots.size(); ++i)
            if (!slots[i].toks.empty() && slots[i].toks == my_toks) { s = i; break; }
        if (s >= 0) {
            save_live(s);
            if (load_slot(s)) {
                live_origin = s;
                live_owner  = owner;
                return true;
            }
        }
        if (had_images) return false;          // overrides gone: cannot rebuild
        save_live(-1);
        rt->reset();
        live_origin = -1;
        live_owner  = owner;
        *kv_imgs    = my_imgs;
        need_reprefill = true;                 // caller re-decodes my_toks
        return true;
    };

    // Parse OpenAI-style messages: plain string content, multimodal content
    // arrays (text / image_url with base64 data URIs), assistant tool_calls,
    // reasoning_content, and tool-role messages. Image bytes go to `images`.
    auto parse_messages = [&cfmt](const json & body, std::vector<std::vector<uint8_t>> & images) {
        std::vector<ChatMessage> msgs;
        if (!body.contains("messages")) return msgs;
        std::map<std::string, std::string> call_names;   // tool_call_id -> tool
        for (auto & m : body["messages"]) {
            ChatMessage cm;
            cm.role = m.value("role", "user");
            if (m.contains("name") && m["name"].is_string()) cm.name = m["name"].get<std::string>();
            const auto & c = m.contains("content") ? m["content"] : json();
            cm.no_content = !c.is_string() && !(c.is_array() && !c.empty());
            if (cm.role == "tool" && cm.name.empty() && m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                const auto it = call_names.find(m["tool_call_id"].get<std::string>());
                if (it != call_names.end()) cm.name = it->second;
            }
            if (c.is_string()) {
                cm.content = c.get<std::string>();
            } else if (c.is_array()) {
                for (auto & item : c) {
                    const std::string type = item.value("type", "");
                    if (type == "text" || item.contains("text")) {
                        cm.parts.push_back(ContentPart::make_text(item.value("text", "")));
                    } else if (type == "image_url" || item.contains("image_url")) {
                        std::string url = item.contains("image_url") && item["image_url"].is_object()
                            ? item["image_url"].value("url", "")
                            : item.value("image_url", "");
                        const size_t comma = url.find(',');
                        if (url.rfind("data:", 0) != 0 || comma == std::string::npos)
                            throw std::runtime_error("image_url must be a base64 data URI");
                        images.push_back(base64_decode(url.substr(comma + 1)));
                        cm.parts.push_back(ContentPart::make_image((int) images.size() - 1));
                    } else {
                        throw std::runtime_error("unsupported content part type: " + type);
                    }
                }
            }
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                cm.reasoning_content = m["reasoning_content"].get<std::string>();
                cm.has_reasoning = true;
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (auto & tc : m["tool_calls"]) {
                    const auto & fn = tc.contains("function") ? tc["function"] : tc;
                    ToolCall call;
                    call.name = fn.value("name", "");
                    if (cfmt.mistral) call.json_body = mistral_call_args(fn);
                    if (cfmt.inkling) {
                        call.json_body = inkling_call_body(call.name, fn);
                        if (tc.contains("id") && tc["id"].is_string()) call_names[tc["id"].get<std::string>()] = call.name;
                    }
                    json args = json::object();
                    if (fn.contains("arguments")) {
                        if (fn["arguments"].is_string()) {
                            try { args = json::parse(fn["arguments"].get<std::string>()); } catch (...) {}
                        } else if (fn["arguments"].is_object()) {
                            args = fn["arguments"];
                        }
                    }
                    for (auto & kv : args.items()) {
                        call.arguments.push_back({ kv.key(),
                            kv.value().is_string() ? kv.value().get<std::string>() : kv.value().dump() });
                        call.arg_literals.push_back(py_literal(kv.value()));
                    }
                    cm.tool_calls.push_back(std::move(call));
                }
            }
            msgs.push_back(std::move(cm));
        }
        return msgs;
    };
    auto make_sampler = [repeat_penalty_default](const json & body) {
        SamplerConfig sc;
        sc.temperature = body.value("temperature", 0.7f);
        sc.top_p       = body.value("top_p", 0.95f);
        sc.top_k       = body.value("top_k", 40);
        sc.seed        = body.value("seed", 0);
        // repetition control (plain decode; MTP is greedy and ignores sampling)
        sc.repeat_penalty    = body.value("repetition_penalty",
                               body.value("repeat_penalty", repeat_penalty_default));
        sc.presence_penalty  = body.value("presence_penalty", 0.0f);
        sc.frequency_penalty = body.value("frequency_penalty", 0.0f);
        sc.repeat_last_n     = body.value("repeat_last_n", 64);
        return sc;
    };

    httplib::Server srv;

    srv.Get("/", [reasoning_default](const httplib::Request &, httplib::Response & res) {
        std::string html = CHAT_HTML;
        // initialise the UI "think" checkbox from the server default
        if (!reasoning_default) {
            const std::string from = "id=\"think\" checked";
            auto p = html.find(from);
            if (p != std::string::npos) html.replace(p, from.size(), "id=\"think\"");
        }
        res.set_content(html, "text/html; charset=utf-8");
    });

    srv.Get("/health", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"status", "ok"}}.dump(), "application/json");
    });

    srv.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        json m = {{"id", model_id}, {"object", "model"}, {"owned_by", "questwend"},
                  {"display", model_display}};
        if (loops_default > 0) m["loops"] = {{"default", loops_default}, {"max", loops_max}, {"auto", loops_auto_ok}};
        json j = {{"object", "list"}, {"data", json::array({ m })}};
        res.set_content(j.dump(), "application/json");
    });

    srv.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try { body = json::parse(req.body); }
        catch (...) { res.status = 400; res.set_content(R"({"error":"invalid json"})", "application/json"); return; }
        if (getenv("QWEN_LOG_RESPONSE"))
            fprintf(stderr, "=== request body ===\n%s\n", req.body.c_str());

        // Omitted (or <= 0) max_tokens means "generate until the context runs
        // out", matching llama.cpp's server: the caller sets a budget only when
        // it wants one. n_ctx is a safe cap because the generation loops also
        // stop on `n_past + 1 >= n_ctx`, which always trips first; both paths
        // then report finish_reason "length". OpenAI's newer spelling
        // max_completion_tokens is accepted as an alias.
        int max_tokens = body.value("max_tokens", body.value("max_completion_tokens", 0));
        if (max_tokens <= 0) max_tokens = n_ctx;
        const bool stream      = body.value("stream", false);
        // OpenAI: with stream_options.include_usage the stream ends with a chunk
        // carrying only the usage (choices: [])
        bool include_usage = false;
        if (body.contains("stream_options") && body["stream_options"].is_object())
            include_usage = body["stream_options"].value("include_usage", false);
        const SamplerConfig sc = make_sampler(body);
        const std::string id   = now_id("chatcmpl-");
        const long long created = (long long) std::time(nullptr);

        // per-request pass count of a looped model; omitted = the server's, not the last one used
        int loops = loops_default;
        if (body.contains("loops") && !body["loops"].is_null()) {
            const auto & l = body["loops"];
            const int most = std::max(loops_max, 1);
            // 0 = auto: think at the default count, answer at 1
            const bool in_range = l.is_number_integer() && l.get<long long>() >= (loops_auto_ok ? 0 : 1)
                                  && l.get<long long>() <= most;
            if (!in_range || (!loops_switch && l.get<int>() != loops_default)) {
                const std::string why = loops_switch ? "loops must be a whole number "
                                                       + std::string(loops_auto_ok ? "0 (auto).." : "1..") + std::to_string(most)
                    : loops_default > 0 ? "loops is fixed at " + std::to_string(loops_default)
                                          + " (start the server with --max-loops to switch)"
                    : "this model has no loops";
                res.status = 400;
                res.set_content(json{{"error", why}}.dump(), "application/json");
                return;
            }
            loops = l.get<int>();
        }
        // auto: the reply's text (from <|content_text|> on) runs at 1 pass
        const bool loops_auto = loops == 0;
        if (loops_auto) loops = loops_default;
        const int answer_loops = loops_auto ? 1 : 0;

        // per-request thinking control: body "reasoning" overrides the server default
        bool reasoning = reasoning_default;
        if (body.contains("reasoning")) reasoning = body["reasoning"].get<bool>();
        else if (body.contains("enable_thinking")) reasoning = body["enable_thinking"].get<bool>();
        // OpenAI's reasoning_effort; Qwen4 renders it (xhigh/high/low/off), "none"
        // or "off" turns thinking off on every model
        std::string effort;
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            effort = body["reasoning_effort"].get<std::string>();
            if (effort == "none" || effort == "off") { effort = "off"; reasoning = false; }
            else if (!body.contains("reasoning") && !body.contains("enable_thinking")) reasoning = true;
            if (!reasoning) effort = "off";
            if (effort != "off" && effort != "xhigh" && effort != "high" && effort != "low") effort.clear();
        }

        // ---- parse messages (text / images / tool calls) and build the prompt ----
        std::vector<std::vector<uint8_t>> images;
        std::vector<ChatMessage> messages;
        std::map<std::string, int> pkind;   // "tool\x1fparam" -> 1 if schema type "string"
        ChatPromptOptions copts;
        copts.reasoning = reasoning;
        copts.effort    = effort;
        // keep past <think> blocks so the re-rendered history tokenizes
        // identically to what was generated -> the prompt prefix cache hits
        copts.preserve_thinking = true;
        ChatPrompt cp;
        auto vembs = std::make_shared<std::vector<std::vector<float>>>();
        std::vector<Runtime::EmbdOverride> ovr;
        try {
            messages = parse_messages(body, images);
            const bool tools_off = body.contains("tool_choice") && body["tool_choice"].is_string()
                && body["tool_choice"].get<std::string>() == "none";
            if (!tools_off && body.contains("tools") && body["tools"].is_array()) {
                // Mistral renders the schemas as sent: read them again in their own order
                nlohmann::ordered_json otools;
                if (cfmt.mistral) otools = nlohmann::ordered_json::parse(req.body)["tools"];
                size_t ti = 0;
                for (auto & t : body["tools"]) {
                    copts.tools_json.push_back(cfmt.inkling ? inkling_tool_spec(t)
                                             : cfmt.mistral ? mistral_tool_spec(otools[ti]) : t.dump());
                    ++ti;
                    // record schema-declared string parameters for the output parser
                    if (!t.contains("function") || !t["function"].is_object()) continue;
                    const auto & fn = t["function"];
                    const std::string fname = fn.value("name", "");
                    if (!fn.contains("parameters") || !fn["parameters"].is_object()) continue;
                    const auto & params = fn["parameters"];
                    if (!params.contains("properties") || !params["properties"].is_object()) continue;
                    for (auto & kv : params["properties"].items()) {
                        const std::string ty = kv.value().is_object() ? kv.value().value("type", "") : "";
                        pkind[fname + '\x1f' + kv.key()] = ty == "string" ? 1 : 0;
                    }
                }
            }
            if (!images.empty()) {
                if (!venc) throw std::runtime_error("image input not available (no mmproj loaded)");
                copts.n_image_tokens = venc->n_image_tokens();
                copts.add_vision_id  = images.size() > 1;
                std::lock_guard<std::mutex> vl(vis_mtx);
                for (const auto & ib : images) {
                    vembs->push_back(venc->encode_bytes(ib.data(), ib.size()));
                    copts.image_tokens.push_back((int) (vembs->back().size() / (size_t) venc->n_embd()));
                }
            }
            cp = build_qwen_prompt(*tok, messages, copts);
            if (getenv("QWEN_LOG_RESPONSE"))
                fprintf(stderr, "=== rendered prompt (%zu tok) ===\n%s\n",
                        cp.ids.size(), tok->decode(cp.ids).c_str());
            for (const auto & sp : cp.image_spans)
                ovr.push_back({ sp.first, sp.count, (*vembs)[sp.image_index].data() });
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
            return;
        }
        // image spans + content hashes for the prefix cache
        std::vector<ImgSpan> spans;
        {
            std::vector<uint64_t> ih;
            for (const auto & ib : images) {
                uint64_t h = 1469598103934665603ull;            // FNV-1a
                for (uint8_t b : ib) { h ^= b; h *= 1099511628211ull; }
                ih.push_back(h);
            }
            for (const auto & sp : cp.image_spans)
                spans.push_back({ sp.first, sp.count, ih[sp.image_index] });
        }

        std::vector<int32_t> prompt = cp.ids;
        const int n_prompt_full = (int) prompt.size();
        const bool req_mtp = mtp;

        // arrival log: the "req:" line below only appears once the runtime is
        // acquired, which can be minutes later behind a running request
        const auto t_recv = lclk::now();
        fprintf(stderr, "[%s] recv: %d tok%s%s\n", clock_hms().c_str(), n_prompt_full,
                images.empty() ? "" : " +img", tlock.busy() ? " (queued)" : "");

        // the prompt must fit the context window with room to generate
        if (n_prompt_full >= n_ctx) {
            res.status = 400;
            res.set_content(json{{"error", "prompt is " + std::to_string(n_prompt_full) +
                " tokens but the context window is " + std::to_string(n_ctx) +
                " (start the server with a larger --n-ctx)"}}.dump(), "application/json");
            return;
        }

        if (stream) {
            res.set_header("Content-Type", "text/event-stream");
            res.set_header("Cache-Control", "no-cache");

            using clk = std::chrono::steady_clock;
            struct State {
                Sampler smp;
                ReplyDecoder dec;
                TicketLock * tl = nullptr;
                bool holding = false;             // we own the runtime lock
                std::vector<int32_t> prompt;
                std::vector<float> logits;
                std::string text;   // accumulated output (for tool-call parsing)
                std::string utf8_pend;            // incomplete UTF-8 tail held between chunks
                // output routing: reasoning -> reasoning_content deltas until
                // </think>, then content until <tool_call>, then withheld
                // (tool-call XML is parsed at finish, not streamed as content)
                enum class Phase { Reason, Content, Tool };
                Phase phase = Phase::Content;
                bool skip_lead = false;           // drop newlines right after </think>
                bool await_think = false;         // lfm2: the reply may open <think> itself
                bool skip_lead_r = false;         // drop newlines right after that <think>
                bool role_sent = false;           // first delta carries role:"assistant"
                std::string hold;                 // marker holdback buffer
                std::string pend_r;               // UTF-8 holdback (reasoning channel)
                std::map<std::string, int> pkind; // tool-arg schema types (see parse_tool_calls)
                std::shared_ptr<Prog> prog = std::make_shared<Prog>();   // prefill progress
                lclk::time_point t_recv;          // arrival (for the queued 0% marker)
                std::string hb;                   // heartbeat: empty-delta chunk (see below)
                std::shared_ptr<std::vector<std::vector<float>>> vembs;   // keep image embds alive
                std::vector<Runtime::EmbdOverride> ovr;
                std::vector<ImgSpan> spans;       // image spans for the prefix cache
                uint64_t sid = 0;                 // request id (live-state ownership)
                Runtime::CacheStats cstat0;       // expert-cache snapshot at prefill start
                bool had_images = false;
                int slice_used = 0;               // tokens emitted in the current slice
                std::vector<int32_t> my_toks;     // kv snapshot at pause (resume key)
                std::vector<ImgSpan> my_imgs;
                size_t resp_base = 0;             // kv index where the response starts (MTP)
                size_t n_sent = 0;                // response tokens delivered (MTP)
                int32_t pending = -1;             // next undecoded token after a pause (MTP)
                bool pending_valid = false;
                size_t pf_pos = 0;                // prompt tokens prefilled so far
                int gen_begin = -1;               // generation-prompt start (abs. index)
                bool pf_done = false;
                bool paused = false, done = false;
                int n_cached = 0;                 // prompt tokens reused from the cache
                int loops = 0;                    // looped model: this request's pass count
                int answer_loops = 0, switch_at = -1;   // auto: the reply's text at answer_loops
                int generated = 0, max_tokens = 0, prompt_tokens = 0;
                bool started = false, finished = false;
                clk::time_point t0, t_prefill, t_first;
                clk::time_point gen_log;          // last long-output progress line
                State(const SamplerConfig & sc, const Tokenizer & t) : smp(sc), dec(t) {}
                ~State() { if (holding && tl) tl->unlock(); }   // client disconnect mid-slice
            };
            auto st = std::make_shared<State>(sc, *tok);
            st->tl = &tlock;
            st->sid = sid_gen.fetch_add(1);
            st->loops = loops;
            st->answer_loops = answer_loops;
            st->prompt = prompt;
            st->max_tokens = max_tokens;
            st->prompt_tokens = (int) prompt.size();
            st->vembs = vembs;
            st->ovr   = std::move(ovr);
            st->spans = std::move(spans);
            st->pkind = std::move(pkind);
            st->gen_begin = cp.gen_prompt_begin;
            st->t_recv = t_recv;
            // Heartbeat sent while queued / between prefill chunks so client
            // body-idle timeouts don't kill a byte-silent stream. An OpenAI
            // chunk with an empty delta (not an SSE comment): every client
            // parses it and applies nothing.
            st->hb = "data: " + dumpj(json{{"id", id}, {"object", "chat.completion.chunk"},
                {"created", created}, {"model", model_id}, {"choices", json::array({
                    {{"index", 0}, {"delta", json::object()}, {"finish_reason", nullptr}}})}}) + "\n\n";
            // the generation prompt pre-opens <think> when reasoning is on, so
            // the stream starts inside the reasoning block
            st->phase = (reasoning && !cfmt.lfm2 && !cfmt.inkling && !cfmt.mistral && tok->token_to_id("<think>") >= 0)
                ? State::Phase::Reason : State::Phase::Content;
            // lfm2 has no pre-opened block (and reasons whether asked to or
            // not): watch the start of the reply instead
            // inkling2 opens it with <|content_thinking|> (read as <think>), and
            // a reply without one starts with <|content_text|> (read as </think>)
            st->await_think = cfmt.lfm2 || cfmt.mistral;   // Mistral opens [THINK] itself too
            st->smp.prime(prompt);   // repetition-penalty window (prompt tail)

            res.set_chunked_content_provider("text/event-stream",
                [&, st, id, created, req_mtp, n_draft, include_usage](size_t, httplib::DataSink & sink) -> bool {
                    if (st->finished) return false;
                    auto finish = [&]() -> bool {
                        if (st->holding) { tlock.unlock(); st->holding = false; }
                        const auto t_end = clk::now();
                        auto ms = [](clk::time_point a, clk::time_point b) {
                            return std::chrono::duration<double, std::milli>(b - a).count();
                        };
                        const double prefill_ms = ms(st->t0, st->t_prefill);
                        const double gen_ms     = ms(st->t_prefill, t_end);
                        const int n_prefilled = st->prompt_tokens - st->n_cached;
                        json timings = {
                            {"prompt_tokens",     st->prompt_tokens},
                            {"cached_tokens",     st->n_cached},
                            {"completion_tokens", st->generated},
                            {"ttft_ms",     ms(st->t0, st->t_first)},
                            {"prefill_tps", prefill_ms > 0 ? n_prefilled  * 1000.0 / prefill_ms : 0.0},
                            {"gen_tps",     gen_ms     > 0 ? st->generated * 1000.0 / gen_ms    : 0.0},
                        };
                        add_llama_timings(timings, st->prompt_tokens, st->n_cached, st->generated, prefill_ms, gen_ms);
                        if (st->loops > 0) {   // answer_loops: the passes the reply's text ran at
                            timings["loops"] = st->loops;
                            timings["answer_loops"] = st->switch_at >= 0 ? st->answer_loops : st->loops;
                            if (st->switch_at >= 0) timings["switch_at"] = st->switch_at;
                        }
                        log_done(st->prompt_tokens, st->n_cached, st->generated,
                                 prefill_ms, gen_ms, st->cstat0);
                        // tool calls: parse the accumulated text; if any, emit them as a
                        // final delta and finish with "tool_calls"
                        std::vector<ParsedToolCall> calls;
                        if (cfmt.inkling) {
                            st->hold = parse_tool_calls_inkling(st->dec.calls(), calls);
                            st->phase = State::Phase::Content;   // what did not parse is shown
                        } else {
                            parse_tool_calls(st->text, calls, &st->pkind, cfmt.lfm2, cfmt.mistral);
                        }
                        if (getenv("QWEN_LOG_RESPONSE")) {
                            fprintf(stderr, "=== raw response ===\n%s\n=== parsed %zu tool call(s) ===\n",
                                    st->text.c_str(), calls.size());
                            for (auto & c : calls)
                                fprintf(stderr, "  %s args=%s\n", c.name.c_str(), c.arguments.c_str());
                        }
                        std::string ev;
                        // flush withheld text: a partial marker that never completed,
                        // or withheld tool XML that turned out to be unparseable
                        // (parsed tool XML stays out of the content stream)
                        if (calls.empty() && !st->hold.empty()) {
                            const bool rphase = st->phase == State::Phase::Reason;
                            std::string tail = rphase ? st->pend_r : st->utf8_pend;
                            if (st->phase == State::Phase::Tool) tail += cfmt.tool_open;
                            tail += st->hold;
                            while (!tail.empty() && (tail.back() == '\n' || tail.back() == ' ')) tail.pop_back();
                            if (!tail.empty()) {
                                json delta;
                                if (!st->role_sent) { delta["role"] = "assistant"; st->role_sent = true; }
                                delta[rphase ? "reasoning_content" : "content"] = tail;
                                json fchunk = {{"id", id}, {"object", "chat.completion.chunk"},
                                    {"created", created}, {"model", model_id}, {"choices", json::array({
                                        {{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})}};
                                ev += "data: " + dumpj(fchunk) + "\n\n";
                            }
                            st->hold.clear();
                        }
                        // "length" when generation was cut by the token budget or
                        // the context limit (e.g. a tool call's big content arg got
                        // truncated before its closing tags, so it could not be
                        // parsed) -> clients retry/extend instead of treating a
                        // partial reply as complete.
                        const bool truncated = calls.empty() &&
                            (st->generated >= st->max_tokens || rt->n_past() + 1 >= n_ctx);
                        const char * fr = truncated ? "length" : "stop";
                        if (!calls.empty()) {
                            json tcs = json::array();
                            for (size_t k = 0; k < calls.size(); ++k)
                                tcs.push_back({{"index", (int) k}, {"id", id + "-tc" + std::to_string(k)},
                                               {"type", "function"},
                                               {"function", {{"name", calls[k].name},
                                                             {"arguments", calls[k].arguments}}}});
                            json delta = {{"tool_calls", tcs}};
                            if (!st->role_sent) { delta["role"] = "assistant"; st->role_sent = true; }
                            json tchunk = {{"id", id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", model_id}, {"choices", json::array({
                                    {{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})}};
                            ev += "data: " + dumpj(tchunk) + "\n\n";
                            fr = "tool_calls";
                        }
                        json fin = {{"id", id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", model_id}, {"timings", timings},
                            {"usage", {{"prompt_tokens", st->prompt_tokens},
                                       {"completion_tokens", st->generated},
                                       {"total_tokens", st->prompt_tokens + st->generated}}},
                            {"choices", json::array({
                                {{"index", 0}, {"delta", json::object()}, {"finish_reason", fr}}})}};
                        ev += "data: " + dumpj(fin) + "\n\n";
                        if (include_usage) {
                            json uchunk = {{"id", id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", model_id}, {"choices", json::array()},
                                {"usage", {{"prompt_tokens", st->prompt_tokens},
                                           {"completion_tokens", st->generated},
                                           {"total_tokens", st->prompt_tokens + st->generated}}},
                                {"timings", timings}};
                            ev += "data: " + dumpj(uchunk) + "\n\n";
                        }
                        ev += "data: [DONE]\n\n";
                        sink.write(ev.data(), ev.size());
                        st->finished = true;
                        sink.done();
                        return false;
                    };
                    auto emit_piece = [&](int32_t t) -> bool {   // SSE chunk(s) for one token
                        // asked every token: not every token has something to write
                        if (!sink.is_writable()) {
                            fprintf(stderr, "[%s] client gone, generation stopped at %d tok\n",
                                    clock_hms().c_str(), st->generated);
                            return false;
                        }
                        if (st->generated == 0) {
                            st->t_first = clk::now();
                            st->gen_log = st->t_first;
                        } else if (clk::now() - st->gen_log >= std::chrono::seconds(10)) {
                            // long-output progress, throttled like the prefill lines
                            const double el = std::chrono::duration<double>(clk::now() - st->t_first).count();
                            fprintf(stderr, "  [%s] gen %d tok, %.1f tok/s\n",
                                    clock_hms().c_str(), st->generated, el > 0 ? st->generated / el : 0.0);
                            st->gen_log = clk::now();
                        }
                        const std::string piece = tok->decode(t);
                        st->text += piece;
                        if (!cfmt.inkling) st->hold += piece;
                        // phase filter: reasoning goes out as reasoning_content
                        // deltas, </think> switches to content, and everything
                        // from <tool_call> on is withheld (parsed at finish);
                        // partial markers at the buffer tail are held back
                        std::string rout, cout_;
                        if (cfmt.inkling) st->dec.add(t, rout, cout_);   // needs no marker search: hold stays empty
                        if (st->await_think) {
                            const size_t lead = st->hold.find_first_not_of(" \n");
                            if (lead == std::string::npos) return true;          // only whitespace so far
                            const std::string head = st->hold.substr(lead);
                            if (head.size() < 8 && (std::string("<think>").compare(0, std::min<size_t>(head.size(), 7), head) == 0 ||
                                                    std::string("</think>").compare(0, head.size(), head) == 0))
                                return true;                                      // could still be <think> / </think>
                            st->await_think = false;
                            if (head.compare(0, 8, "</think>") == 0) {            // an empty reasoning block
                                st->hold = head.substr(8);
                                st->skip_lead = true;
                            }
                            if (head.compare(0, 7, "<think>") == 0) {
                                st->hold = head.substr(7);
                                st->phase = State::Phase::Reason;
                                st->skip_lead_r = true;
                            }
                        }
                        for (bool again = true; again; ) {
                            again = false;
                            // Tool phase: keep accumulating in hold — flushed as
                            // content at finish if it turns out to be unparseable
                            if (st->phase == State::Phase::Tool) break;
                            const bool rphase = st->phase == State::Phase::Reason;
                            const char * marker = rphase ? "</think>" : cfmt.tool_open.c_str();
                            const size_t mlen   = rphase ? 8 : cfmt.tool_open.size();
                            const size_t p = st->hold.find(marker);
                            if (p == std::string::npos) {
                                const size_t hb = marker_holdback(st->hold, marker, mlen);
                                if (st->hold.size() > hb) {
                                    (rphase ? rout : cout_) += st->hold.substr(0, st->hold.size() - hb);
                                    st->hold.erase(0, st->hold.size() - hb);
                                }
                            } else {
                                std::string before = st->hold.substr(0, p);
                                while (!before.empty() && (before.back() == '\n' || before.back() == ' ' ||
                                                           before.back() == '\t' || before.back() == '\r'))
                                    before.pop_back();
                                (rphase ? rout : cout_) += before;
                                st->hold.erase(0, p + mlen);
                                st->phase = rphase ? State::Phase::Content : State::Phase::Tool;
                                st->skip_lead = rphase;
                                again = true;
                            }
                        }
                        if (st->skip_lead_r && !rout.empty()) {  // newlines after an opened <think>
                            size_t i = 0;
                            while (i < rout.size() && rout[i] == '\n') ++i;
                            rout.erase(0, i);
                            if (!rout.empty()) st->skip_lead_r = false;
                        }
                        if (st->skip_lead && !cout_.empty()) {   // newlines after </think>
                            size_t i = 0;
                            while (i < cout_.size() && cout_[i] == '\n') ++i;
                            cout_.erase(0, i);
                            if (!cout_.empty()) st->skip_lead = false;
                        }
                        rout  = utf8_clip(st->pend_r,    rout);
                        cout_ = utf8_clip(st->utf8_pend, cout_);
                        std::string ev;
                        auto add_chunk = [&](const char * field, const std::string & s) {
                            json delta;
                            if (!st->role_sent) { delta["role"] = "assistant"; st->role_sent = true; }
                            delta[field] = s;
                            json chunk = {{"id", id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", model_id}, {"choices", json::array({
                                    {{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}})}};
                            ev += "data: " + dumpj(chunk) + "\n\n";
                        };
                        if (!rout.empty())  add_chunk("reasoning_content", rout);
                        if (!cout_.empty()) add_chunk("content", cout_);
                        if (ev.empty()) return true;               // nothing complete to send yet
                        return sink.write(ev.data(), ev.size());
                    };
                    try {
                        const bool was_holding = st->holding;
                        if (!st->holding) {
                            // Waiting for the runtime can take minutes behind a long
                            // request. An SSE stream that stays byte-silent that long
                            // gets killed by client body-idle timeouts (Node/undici
                            // defaults to 300 s -> OpenCode reports "terminated"), so
                            // heartbeat (empty-delta chunk, st->hb) every 10 s; a
                            // failed write doubles as disconnect detection while
                            // still queued. QWEN_HEARTBEAT=0 restores the plain
                            // blocking wait (pre-heartbeat behavior, for A/B tests).
                            if (hb_on) {
                                while (!tlock.lock_for(std::chrono::seconds(10))) {
                                    if (!sink.is_writable() || !sink.write(st->hb.data(), st->hb.size())) {
                                        fprintf(stderr, "[%s] client gone while queued, dropping request\n", clock_hms().c_str());
                                        st->finished = true;
                                        return false;
                                    }
                                }
                            } else {
                                tlock.lock();
                            }
                            st->holding = true;
                        }
                        if (!was_holding) {
                            st->slice_used = 0;   // fresh slice on (re)acquisition
                            *cur_prog = st->prog; // progress lines report this request
                        }

                        // clip the image-embedding overrides to a prompt chunk
                        // [pos, pos+n), shifting indices to be chunk-relative
                        const int ne = (int) model->hparams().n_embd;
                        auto chunk_ovr = [&](size_t pos, size_t n) {
                            std::vector<Runtime::EmbdOverride> covr;
                            for (const auto & o : st->ovr) {
                                const int lo = std::max(o.first, (int) pos);
                                const int hi = std::min(o.first + o.count, (int) (pos + n));
                                if (lo < hi) covr.push_back({ lo - (int) pos, hi - lo,
                                                              o.data + (size_t) (lo - o.first) * ne });
                            }
                            return covr;
                        };
                        // prefill slice unit: token slices would be too fine (batch
                        // efficiency), so prefill works in coarser chunks; a client
                        // disconnect / a yield to a queued request happens between
                        // chunks instead of after the whole prefill. With expert
                        // offload, per-chunk expert fetch is amortized over the chunk
                        // (layer-major prefill), so bigger chunks = less streaming:
                        // 4096 by default, QWEN_PF_CHUNK / --pf-chunk to tune.
                        // Deliberately NOT tied to --time-slice: shrinking prefill
                        // chunks to the slice length would destroy the layer-major
                        // fetch amortization on the offload tiers.
                        static const size_t pf_chunk = []{
                            const char * c = getenv("QWEN_PF_CHUNK");
                            const int v = c ? atoi(c) : 0;
                            return (size_t) (v >= 1 ? v : 4096);
                        }();

                        // ---- MTP self-speculative decode: one time slice per provider
                        // call (the whole run when --time-slice is off / uncontended) ----
                        if (req_mtp) {
                            if (!st->started) {
                                st->started = true;
                                st->t0 = clk::now();
                                st->had_images = !st->ovr.empty();
                                st->n_cached = prepare_prompt(st->loops, st->prompt, st->ovr, std::move(st->spans), st->sid, st->prog, st->t_recv);
                                st->cstat0 = rt->cache_stats();
                                st->my_imgs = *kv_imgs;
                                st->resp_base = rt->kv_tokens().size() + st->prompt.size();
                                st->t_prefill = st->t_first = st->t0;   // defaults if 0 tokens
                            } else if (!was_holding) {
                                bool reprefill = false;
                                if (!ensure_state(st->sid, st->my_toks, st->my_imgs, st->had_images, reprefill)) {
                                    fprintf(stderr, "time-slice: state lost (image request), truncating stream\n");
                                    return finish();
                                }
                                if (reprefill) rt->prefill(st->my_toks, true);   // exact rebuild incl nextn KV
                            }

                            // ---- preemptible prefill: all but the last chunk; the
                            // final chunk goes through generate_mtp below ----
                            while (st->prompt.size() - st->pf_pos > pf_chunk) {
                                // heartbeat between chunks: keeps client body-idle
                                // timeouts at bay; a failed write = client gone
                                if (!sink.is_writable() || (hb_on && !sink.write(st->hb.data(), st->hb.size()))) {
                                    fprintf(stderr, "[%s] client gone during prefill (%zu/%zu), aborting\n", clock_hms().c_str(),
                                            st->pf_pos, st->prompt.size());
                                    st->finished = true; tlock.unlock(); st->holding = false;
                                    return false;
                                }
                                st->prog->base = (int) st->pf_pos;   // overall-progress offset
                                rt->set_embd_overrides(chunk_ovr(st->pf_pos, pf_chunk));
                                rt->prefill(std::vector<int32_t>(st->prompt.begin() + st->pf_pos,
                                                                 st->prompt.begin() + st->pf_pos + pf_chunk), true);
                                rt->snapshot_ckpt();           // rewind point at the chunk boundary
                                st->pf_pos += pf_chunk;
                                if (yieldable()) {                       // yield mid-prefill
                                    st->my_toks = rt->kv_tokens();
                                    st->my_imgs = *kv_imgs;
                                    if (getenv("QWEN_CACHE_DEBUG"))
                                        fprintf(stderr, "[%s] time-slice: prefill yield at %zu/%zu (sid=%llu)\n", clock_hms().c_str(),
                                                st->pf_pos, st->prompt.size(), (unsigned long long) st->sid);
                                    tlock.unlock(); st->holding = false;
                                    return true;
                                }
                            }
                            // checkpoint at the generation-prompt boundary: a future
                            // request that rewrites this turn's output (e.g. drops
                            // the reasoning) re-tokenizes identically up to here
                            const int gen_rel = st->gen_begin < 0 ? -1 : st->gen_begin - st->n_cached;
                            if (gen_rel > (int) st->pf_pos && gen_rel < (int) st->prompt.size()) {
                                st->prog->base = (int) st->pf_pos;
                                rt->set_embd_overrides(chunk_ovr(st->pf_pos, gen_rel - st->pf_pos));
                                rt->prefill(std::vector<int32_t>(st->prompt.begin() + st->pf_pos,
                                                                 st->prompt.begin() + gen_rel), true);
                                rt->snapshot_ckpt();
                                st->pf_pos = gen_rel;
                            }
                            std::vector<int32_t> rp;             // tokens to feed generate_mtp
                            if (st->pf_pos < st->prompt.size()) {
                                st->prog->base = (int) st->pf_pos;     // overall-progress offset
                                rp.assign(st->prompt.begin() + st->pf_pos, st->prompt.end());
                                rt->set_embd_overrides(chunk_ovr(st->pf_pos, rp.size()));
                                st->pf_pos = st->prompt.size();
                            }

                            // deliver confirmed tokens a mid-cycle pause left unsent, then
                            // the pending (undecoded) one; they precede anything new
                            const std::vector<int32_t> & src = rt->kv_tokens();
                            for (size_t i = st->resp_base + st->n_sent; i < src.size(); ++i) {
                                const int32_t t = src[i];
                                if (is_stop(t)) return finish();
                                if (!emit_piece(t)) return finish();    // client gone
                                ++st->n_sent; ++st->slice_used;
                                if (++st->generated >= st->max_tokens) return finish();
                            }
                            if (st->pending_valid) {
                                const int32_t t = st->pending;
                                st->pending_valid = false;
                                if (is_stop(t) || rt->n_past() + 1 >= n_ctx) return finish();
                                if (!emit_piece(t)) return finish();
                                ++st->n_sent; ++st->slice_used;
                                if (++st->generated >= st->max_tokens) return finish();
                                rp.push_back(t);                        // decode it as the tail
                            } else if (st->started && rp.empty()) {
                                return finish();                        // nothing to resume from
                            }

                            bool first = !was_holding && st->generated == 0;
                            int32_t pending = -1;
                            st->paused = st->done = false;
                            // checkpoint once the prompt is fully in KV: the next
                            // request rewinds here if the client rewrites this turn
                            const bool ckpt = st->generated == 0;
                            rt->set_mtp_sampler([&](const std::vector<float> & l) {
                                const int32_t t = st->smp.sample(l);
                                st->smp.accept(t);
                                return t;
                            });
                            rt->generate_mtp(rp, st->max_tokens - st->generated, n_draft,
                                             [&](int32_t t) -> bool {
                                if (is_stop(t) || rt->n_past() + 1 >= n_ctx) { st->done = true; return false; }
                                if (time_slice > 0 && st->slice_used >= time_slice) {
                                    if (yieldable()) { st->paused = true; return false; }
                                    st->slice_used = 0;     // nobody waiting: fresh slice
                                }
                                if (first) { st->t_prefill = st->t_first = clk::now(); first = false; }
                                if (!emit_piece(t)) { st->done = true; return false; }   // client gone
                                ++st->slice_used; ++st->n_sent;
                                st->generated++;
                                return st->generated < st->max_tokens;
                            }, &pending, ckpt);
                            rt->set_mtp_sampler(nullptr);

                            if (st->paused && !st->done) {              // yield the runtime
                                st->pending = pending;
                                st->pending_valid = true;
                                st->my_toks = rt->kv_tokens();
                                st->my_imgs = *kv_imgs;
                                if (getenv("QWEN_CACHE_DEBUG"))
                                    fprintf(stderr, "[%s] time-slice: yield at %d tokens (sid=%llu)\n", clock_hms().c_str(),
                                            st->generated, (unsigned long long) st->sid);
                                tlock.unlock(); st->holding = false;
                                return true;                            // resumed on the next call
                            }
                            return finish();
                        }

                        // ---- plain decode: one token per provider call ----
                        if (!st->started) {
                            st->started = true;
                            st->t0 = clk::now();
                            st->had_images = !st->ovr.empty();
                            st->n_cached = prepare_prompt(st->loops, st->prompt, st->ovr, std::move(st->spans), st->sid, st->prog, st->t_recv);
                            st->cstat0 = rt->cache_stats();
                            st->my_imgs = *kv_imgs;
                        } else if (!was_holding) {
                            // resumed after yielding the runtime at a slice boundary
                            bool reprefill = false;
                            if (!ensure_state(st->sid, st->my_toks, st->my_imgs, st->had_images, reprefill)) {
                                fprintf(stderr, "time-slice: state lost (image request), truncating stream\n");
                                return finish();
                            }
                            if (reprefill) st->logits = rt->decode(st->my_toks);
                        }
                        // preemptible prefill: the last chunk's logits feed sampling
                        while (st->pf_pos < st->prompt.size()) {
                            // heartbeat between chunks: keeps client body-idle
                            // timeouts at bay; a failed write = client gone
                            if (!sink.is_writable() || (hb_on && !sink.write(st->hb.data(), st->hb.size()))) {
                                fprintf(stderr, "[%s] client gone during prefill (%zu/%zu), aborting\n", clock_hms().c_str(),
                                        st->pf_pos, st->prompt.size());
                                st->finished = true; tlock.unlock(); st->holding = false;
                                return false;
                            }
                            size_t n = std::min(pf_chunk, st->prompt.size() - st->pf_pos);
                            // split at the generation-prompt boundary so a snapshot
                            // lands exactly where a rewritten last turn diverges
                            const int gen_rel = st->gen_begin < 0 ? -1 : st->gen_begin - st->n_cached;
                            if (gen_rel > (int) st->pf_pos && gen_rel < (int) (st->pf_pos + n))
                                n = (size_t) gen_rel - st->pf_pos;
                            st->prog->base = (int) st->pf_pos;   // overall-progress offset
                            rt->set_embd_overrides(chunk_ovr(st->pf_pos, n));
                            st->logits = rt->decode(std::vector<int32_t>(st->prompt.begin() + st->pf_pos,
                                                                         st->prompt.begin() + st->pf_pos + n));
                            rt->snapshot_ckpt();   // rewind point (incl. prompt end)
                            st->pf_pos += n;
                            if (st->pf_pos < st->prompt.size() && yieldable()) {
                                st->my_toks = rt->kv_tokens();           // yield mid-prefill
                                st->my_imgs = *kv_imgs;
                                if (getenv("QWEN_CACHE_DEBUG"))
                                    fprintf(stderr, "[%s] time-slice: prefill yield at %zu/%zu (sid=%llu)\n", clock_hms().c_str(),
                                            st->pf_pos, st->prompt.size(), (unsigned long long) st->sid);
                                tlock.unlock(); st->holding = false;
                                return true;
                            }
                        }
                        if (!st->pf_done) {
                            st->pf_done = true;
                            st->t_prefill = clk::now();
                            st->t_first   = st->t_prefill;   // overwritten on the first emitted token
                        }
                        int next = st->smp.sample(st->logits);
                        st->smp.accept(next);   // repetition-penalty window
                        // stop on EOS, token budget, or context limit (avoids overflow crash)
                        if (is_stop(next) || st->generated >= st->max_tokens || rt->n_past() + 1 >= n_ctx)
                            return finish();
                        if (!emit_piece(next)) { st->finished = true; tlock.unlock(); st->holding = false; return false; }
                        st->generated++;
                        if (st->answer_loops > 0 && st->switch_at < 0 && next == content_tok && st->answer_loops != rt->loops()) {
                            st->switch_at = st->generated;
                            switch_answer(st->answer_loops);
                        }
                        st->logits = rt->decode({ next });
                        if (time_slice > 0 && ++st->slice_used >= time_slice && yieldable()) {
                            st->my_toks = rt->kv_tokens();   // yield the runtime
                            st->my_imgs = *kv_imgs;
                            if (getenv("QWEN_CACHE_DEBUG"))
                                fprintf(stderr, "[%s] time-slice: yield at %d tokens (sid=%llu)\n", clock_hms().c_str(),
                                        st->generated, (unsigned long long) st->sid);
                            tlock.unlock(); st->holding = false;
                        }
                        return true;
                    } catch (const std::exception & e) {
                        fprintf(stderr, "stream error: %s\n", e.what());
                        if (st->holding) { rt->reset(); live_owner = 0; }   // state unknown
                        return finish();
                    }
                });
            return;
        }

        // non-streaming
        std::string text;
        ReplyDecoder dec(*tok);
        auto take = [&](int32_t t) {
            text += tok->decode(t);
            std::string r, c;
            if (cfmt.inkling) dec.add(t, r, c);
        };
        int generated = 0, n_cached = 0;
        bool switched = false;
        int switch_at = -1;
        Runtime::CacheStats cstat0;
        using clk = std::chrono::steady_clock;
        clk::time_point t0, t_prefill = {}, t_end = {};
        try {
            struct Guard {
                TicketLock & t;
                Guard(TicketLock & t_) : t(t_) { t.lock(); }
                ~Guard() { t.unlock(); }
            } lk(tlock);
            auto prog = std::make_shared<Prog>();
            n_cached = prepare_prompt(loops, prompt, ovr, std::move(spans), 0, prog, t_recv);
            cstat0 = rt->cache_stats();
            t0 = clk::now();
            // checkpoint at the generation-prompt boundary (see streaming path)
            const int gen_rel = cp.gen_prompt_begin < 0 ? -1 : cp.gen_prompt_begin - n_cached;
            if (req_mtp) {
                t_prefill = t0;
                if (!ovr.empty()) rt->set_embd_overrides(ovr);   // vision
                if (gen_rel > 0 && gen_rel < (int) prompt.size() && ovr.empty()) {
                    rt->prefill(std::vector<int32_t>(prompt.begin(), prompt.begin() + gen_rel), true);
                    rt->snapshot_ckpt();
                    prompt.erase(prompt.begin(), prompt.begin() + gen_rel);
                }
                bool first = true;
                clk::time_point glog = clk::now();
                Sampler msmp(sc);
                msmp.prime(prompt);
                rt->set_mtp_sampler([&](const std::vector<float> & l) {
                    const int32_t t = msmp.sample(l);
                    msmp.accept(t);
                    return t;
                });
                rt->generate_mtp(prompt, max_tokens, n_draft, [&](int32_t t) -> bool {
                    if (is_stop(t) || rt->n_past() + 1 >= n_ctx) return false;
                    if (first) { t_prefill = clk::now(); glog = t_prefill; first = false; }
                    take(t);
                    ++generated;
                    if (clk::now() - glog >= std::chrono::seconds(10)) {   // long-output progress
                        const double el = std::chrono::duration<double>(clk::now() - t_prefill).count();
                        fprintf(stderr, "  [%s] gen %d tok, %.1f tok/s\n",
                                clock_hms().c_str(), generated, el > 0 ? generated / el : 0.0);
                        glog = clk::now();
                    }
                    return generated < max_tokens;
                }, nullptr, /*ckpt_after_prefill=*/true);
                rt->set_mtp_sampler(nullptr);
            } else {
                Sampler smp(sc);
                if (!ovr.empty()) rt->set_embd_overrides(ovr);   // vision
                if (gen_rel > 0 && gen_rel < (int) prompt.size() && ovr.empty()) {
                    rt->decode(std::vector<int32_t>(prompt.begin(), prompt.begin() + gen_rel));
                    rt->snapshot_ckpt();
                    prompt.erase(prompt.begin(), prompt.begin() + gen_rel);
                }
                auto logits = rt->decode(prompt);
                rt->snapshot_ckpt();   // rewind point at prompt end
                t_prefill = clk::now();
                smp.prime(cp.ids);     // repetition-penalty window (prompt tail)
                clk::time_point glog = clk::now();
                for (int t = 0; t < max_tokens; ++t) {
                    int next = smp.sample(logits);
                    smp.accept(next);
                    if (is_stop(next) || rt->n_past() + 1 >= n_ctx) break;
                    take(next);
                    ++generated;
                    if (answer_loops > 0 && !switched && next == content_tok && answer_loops != rt->loops()) {
                        switched = true;
                        switch_at = generated;
                        switch_answer(answer_loops);
                    }
                    if (clk::now() - glog >= std::chrono::seconds(10)) {   // long-output progress
                        const double el = std::chrono::duration<double>(clk::now() - t_prefill).count();
                        fprintf(stderr, "  [%s] gen %d tok, %.1f tok/s\n",
                                clock_hms().c_str(), generated, el > 0 ? generated / el : 0.0);
                        glog = clk::now();
                    }
                    logits = rt->decode({ next });
                }
            }
            t_end = clk::now();
        } catch (const std::exception & e) {
            fprintf(stderr, "generation error: %s\n", e.what());  // return what we have
            rt->reset();   // state unknown: invalidate the prefix cache
            if (t_end == clk::time_point{}) t_end = clk::now();
        }
        auto ms = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        const double prefill_ms = ms(t0, t_prefill);
        const double gen_ms     = ms(t_prefill, t_end);
        log_done(n_prompt_full, n_cached, generated, prefill_ms, gen_ms, cstat0);
        // split reasoning off, then parse tool calls out of the content
        std::string think;
        std::vector<ParsedToolCall> calls;
        std::string content;
        if (cfmt.inkling) {
            think   = dec.reasoning();
            content = dec.content();
            const std::string unparsed = parse_tool_calls_inkling(dec.calls(), calls);
            if (calls.empty()) content += unparsed;
        } else {
            content = parse_tool_calls(split_reasoning(text, think), calls, &pkind, cfmt.lfm2, cfmt.mistral);
        }
        if (getenv("QWEN_LOG_RESPONSE")) {
            fprintf(stderr, "=== raw response ===\n%s\n=== parsed %zu tool call(s) ===\n",
                    text.c_str(), calls.size());
            for (auto & c : calls)
                fprintf(stderr, "  %s args=%s\n", c.name.c_str(), c.arguments.c_str());
        }
        json msg = {{"role", "assistant"}};
        msg["content"] = content;
        if (!think.empty()) msg["reasoning_content"] = think;
        if (!calls.empty()) {
            json tcs = json::array();
            for (size_t k = 0; k < calls.size(); ++k)
                tcs.push_back({{"id", id + "-tc" + std::to_string(k)}, {"type", "function"},
                               {"function", {{"name", calls[k].name},
                                             {"arguments", calls[k].arguments}}}});
            msg["tool_calls"] = tcs;
        }
        const bool truncated = calls.empty() &&
            (generated >= max_tokens || rt->n_past() + 1 >= n_ctx);
        const char * fr = !calls.empty() ? "tool_calls" : (truncated ? "length" : "stop");
        json resp = {
            {"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", model_id},
            {"choices", json::array({
                {{"index", 0}, {"message", msg},
                 {"finish_reason", fr}}})},
            {"usage", {{"prompt_tokens", n_prompt_full},
                       {"completion_tokens", generated},
                       {"total_tokens", n_prompt_full + generated}}},
            {"timings", {{"prompt_tokens", n_prompt_full},
                         {"cached_tokens", n_cached},
                         {"completion_tokens", generated},
                         {"ttft_ms", prefill_ms},
                         {"prefill_tps", prefill_ms > 0 ? (n_prompt_full - n_cached) * 1000.0 / prefill_ms : 0.0},
                         {"gen_tps", gen_ms > 0 ? generated * 1000.0 / gen_ms : 0.0}}}
        };
        add_llama_timings(resp["timings"], n_prompt_full, n_cached, generated, prefill_ms, gen_ms);
        if (loops > 0) {   // answer_loops: the passes the reply's text ran at
            resp["timings"]["loops"] = loops;
            resp["timings"]["answer_loops"] = switched ? answer_loops : loops;
            if (switched) resp["timings"]["switch_at"] = switch_at;
        }
        res.set_content(dumpj(resp), "application/json");
    });

    // generous timeouts: a single token (esp. SSD/offload prefill) can take a while
    srv.set_read_timeout(600, 0);
    srv.set_write_timeout(600, 0);
    srv.set_keep_alive_timeout(600);

    fprintf(stderr, "QuestWend server: http://%s:%d  (chat UI at /, model: %s)\n",
            host.c_str(), port, model_id.c_str());
    const bool ok = srv.listen(host.c_str(), port);
    if (!ok) fprintf(stderr, "failed to bind %s:%d\n", host.c_str(), port);
    venc.reset();
    if (vis_backend) ggml_backend_free(vis_backend);
    return ok ? 0 : 1;
}
