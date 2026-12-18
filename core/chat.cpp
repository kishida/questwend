#include "chat.h"

#include <stdexcept>

namespace questwend {

namespace {

std::string ltrim_ws(std::string s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return s.substr(i);
}
std::string rtrim_ws(std::string s) {
    size_t e = s.size();
    while (e > 0 && (s[e-1] == ' ' || s[e-1] == '\t' || s[e-1] == '\n' || s[e-1] == '\r')) --e;
    return s.substr(0, e);
}
std::string trim_ws(std::string s) { return rtrim_ws(ltrim_ws(std::move(s))); }

bool starts_with(const std::string & s, const char * p) { return s.rfind(p, 0) == 0; }
bool ends_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// Fixed tool-calling instruction block (verbatim from the Qwen3.6 template).
const char * TOOL_INSTRUCTIONS =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n</IMPORTANT>";

// Plain text of a message (text parts concatenated; image parts ignored).
std::string flat_text(const ChatMessage & m) {
    if (m.parts.empty()) return m.content;
    std::string s;
    for (const auto & p : m.parts)
        if (p.kind == ContentPart::Kind::Text) s += p.text;
    return s;
}

bool has_image(const ChatMessage & m) {
    for (const auto & p : m.parts)
        if (p.kind == ContentPart::Kind::Image) return true;
    return false;
}

// lfm2 / LFM2.5 chat template (hand-coded, like the Qwen one below):
//   <|startoftext|>[<|im_start|>system\n{system}[\nList of tools: [{t1}, {t2}]]<|im_end|>\n]
//   <|im_start|>{role}\n{content}<|im_end|>\n ...
//   <|im_start|>assistant\n
// An assistant turn is "<think>{reasoning}</think>{content}" (no newlines),
// its tool calls "<|tool_call_start|>[f(a='x', b=1)]<|tool_call_end|>", and a
// tool result is an ordinary "tool" role turn. The model opens <think> itself;
// there is no enable_thinking switch.
ChatPrompt build_lfm2_prompt(const Tokenizer & tok,
                             const std::vector<ChatMessage> & messages,
                             const ChatPromptOptions & opts) {
    const int32_t im_start    = tok.token_to_id("<|im_start|>");
    const int32_t im_end      = tok.token_to_id("<|im_end|>");
    const int32_t think_open  = tok.token_to_id("<think>");
    const int32_t think_close = tok.token_to_id("</think>");
    const int32_t call_open   = tok.token_to_id("<|tool_call_start|>");
    const int32_t call_close  = tok.token_to_id("<|tool_call_end|>");

    ChatPrompt out;
    auto & ids = out.ids;
    auto emit_text = [&](const std::string & s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, /*add_bos=*/false, /*parse_special=*/false);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    auto emit_tok = [&](int32_t t) { ids.push_back(t); };

    if (tok.chat_wants_bos() && tok.bos() >= 0) emit_tok(tok.bos());

    for (const auto & m : messages)
        if (has_image(m)) throw std::runtime_error("chat: image input is not supported for lfm2");

    // ---- system prompt, with the tool list appended ----
    size_t msg_begin = 0;
    std::string system;
    if (!messages.empty() && messages[0].role == "system") {
        system = flat_text(messages[0]);
        msg_begin = 1;
    }
    if (!opts.tools_json.empty()) {
        if (!system.empty()) system += "\n";
        system += "List of tools: [";
        for (size_t k = 0; k < opts.tools_json.size(); ++k)
            system += (k ? ", " : "") + opts.tools_json[k];
        system += "]";
    }
    if (!system.empty()) {
        emit_tok(im_start);
        emit_text("system\n" + system);
        emit_tok(im_end);
        emit_text("\n");
    }

    int last_user = -1;
    for (size_t i = msg_begin; i < messages.size(); ++i)
        if (messages[i].role == "user") last_user = (int) i;

    for (size_t i = msg_begin; i < messages.size(); ++i) {
        const auto & m = messages[i];
        emit_tok(im_start);
        emit_text(m.role + "\n");
        if (m.role == "assistant") {
            const bool recent = opts.preserve_thinking || (int) i > last_user;
            if (m.has_reasoning && recent) {
                emit_tok(think_open);
                emit_text(m.reasoning_content);
                emit_tok(think_close);
            }
            std::string content = flat_text(m);
            if (!recent && content.find("</think>") != std::string::npos)
                content = trim_ws(content.substr(content.rfind("</think>") + 8));
            emit_text(content);
            if (!m.tool_calls.empty()) {
                emit_tok(call_open);
                std::string calls = "[";
                for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                    const auto & tc = m.tool_calls[k];
                    calls += (k ? ", " : "") + tc.name + "(";
                    for (size_t a = 0; a < tc.arguments.size(); ++a) {
                        // the server supplies Python literals; without them a
                        // value is quoted as a string, which is what it most
                        // often is
                        const std::string lit = a < tc.arg_literals.size()
                            ? tc.arg_literals[a] : "'" + tc.arguments[a].second + "'";
                        calls += (a ? ", " : "") + tc.arguments[a].first + "=" + lit;
                    }
                    calls += ")";
                }
                emit_text(calls + "]");
                emit_tok(call_close);
            }
        } else {
            emit_text(flat_text(m));
        }
        emit_tok(im_end);
        emit_text("\n");
    }

    if (opts.add_generation_prompt) {
        out.gen_prompt_begin = (int) ids.size();
        emit_tok(im_start);
        emit_text("assistant\n");
        // opts.reasoning has no effect: the template has no switch, and an
        // empty <think></think> prefill does not stop LFM2.5 from reasoning
        // (it reopens the block or emits a stray </think>, llama.cpp too).
    }
    return out;
}

// Qwen4 chat template (hand-coded from the GGUF's jinja):
//   <|im_start|>system\nReasoning effort is set to {effort}.[\n\n# Tools ...]<|im_end|>\n
//   <|im_start|>{system|user}\n{content}<|im_end|>\n
//   <|im_start|>assistant\n<think>{reasoning}</think>{content}{calls}<|im_end|>\n
//   <|im_start|>tool\n{result}\n<|im_end|>\n
//   <|im_start|>assistant\n<think>[</think> when effort is off]
// The effort turn is always there and comes first; a caller's system message is
// a turn of its own after it. Message text is never trimmed except the
// assistant's reasoning and content, and a tool result is its own role rather
// than a <tool_response> inside a user turn. Not reproduced: the template's
// reordering of tool results by tool_call_id (results are kept in input order).
ChatPrompt build_qwen4_prompt(const Tokenizer & tok,
                              const std::vector<ChatMessage> & messages,
                              const ChatPromptOptions & opts) {
    const int32_t im_start    = tok.token_to_id("<|im_start|>");
    const int32_t im_end      = tok.token_to_id("<|im_end|>");
    const int32_t think_open  = tok.token_to_id("<think>");
    const int32_t think_close = tok.token_to_id("</think>");
    const int32_t vis_start   = tok.token_to_id("<|vision_start|>");
    const int32_t vis_end     = tok.token_to_id("<|vision_end|>");
    const int32_t image_pad   = tok.token_to_id("<|image_pad|>");
    if (im_start < 0 || im_end < 0 || think_open < 0 || think_close < 0)
        throw std::runtime_error("chat: qwen4 vocabulary lacks <|im_start|>/<|im_end|>/<think>");

    std::string effort = opts.effort.empty() ? (opts.reasoning ? "high" : "off") : opts.effort;
    if (effort == "none") effort = "off";
    if (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off")
        throw std::runtime_error("chat: reasoning effort must be xhigh, high, low or off, got " + effort);

    ChatPrompt out;
    auto & ids = out.ids;
    auto emit_text = [&](const std::string & s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, /*add_bos=*/false, /*parse_special=*/false);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    // template structure: <tool_call> and </tool_call> are control tokens
    auto emit_markup = [&](const std::string & s) {
        const auto v = tok.encode(s, /*add_bos=*/false, /*parse_special=*/true);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    auto emit_tok = [&](int32_t t) { ids.push_back(t); };
    auto emit_content = [&](const ChatMessage & m) {
        if (m.parts.empty()) { emit_text(m.content); return; }
        for (const auto & p : m.parts) {
            if (p.kind == ContentPart::Kind::Text) { emit_text(p.text); continue; }
            if (vis_start < 0 || image_pad < 0 || vis_end < 0)
                throw std::runtime_error("chat: model has no vision tokens (<|image_pad|>)");
            emit_tok(vis_start);
            ChatPrompt::ImageSpan span;
            span.first = (int) ids.size();
            span.count = p.image_index >= 0 && p.image_index < (int) opts.image_tokens.size()
                       ? opts.image_tokens[(size_t) p.image_index]
                       : (opts.n_image_tokens > 0 ? opts.n_image_tokens : 1);
            span.image_index = p.image_index;
            ids.insert(ids.end(), (size_t) span.count, image_pad);
            out.image_spans.push_back(span);
            emit_tok(vis_end);
        }
    };

    // ---- the effort turn, with the tool list ----
    emit_tok(im_start);
    emit_text("system\nReasoning effort is set to " + effort + ".");
    if (!opts.tools_json.empty()) {
        emit_markup("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const auto & j : opts.tools_json) emit_text(j + "\n");
        emit_markup("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                    "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    emit_tok(im_end);
    emit_text("\n");

    int last_user = -1;
    for (size_t i = 0; i < messages.size(); ++i)
        if (messages[i].role == "user") last_user = (int) i;

    for (size_t i = 0; i < messages.size(); ++i) {
        const auto & m = messages[i];
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            if (role == "system" && has_image(m))
                throw std::runtime_error("chat: system message cannot contain images");
            emit_tok(im_start);
            emit_text(role + "\n");
            emit_content(m);
            emit_tok(im_end);
            emit_text("\n");
        } else if (role == "assistant") {
            if (has_image(m)) throw std::runtime_error("chat: assistant message cannot contain images");
            std::string content = flat_text(m), reasoning;
            if (m.has_reasoning) {
                reasoning = m.reasoning_content;
            } else if (content.compare(0, 7, "<think>") == 0 && content.find("</think>") != std::string::npos) {
                // a reply echoed back with its reasoning inline
                const size_t c = content.find("</think>");
                reasoning = content.substr(7, c - 7);
                content   = content.substr(c + 8);
            }
            if (!opts.preserve_thinking && (int) i < last_user) reasoning.clear();
            emit_tok(im_start);
            emit_text("assistant\n");
            emit_tok(think_open);
            emit_text(trim_ws(reasoning));
            emit_tok(think_close);
            emit_text(trim_ws(content));
            for (const auto & tc : m.tool_calls) {
                emit_markup("<tool_call>");
                std::string s = "\n<function=" + tc.name + ">\n";
                for (const auto & arg : tc.arguments)
                    s += "<parameter=" + arg.first + ">\n" + arg.second + "\n</parameter>\n";
                emit_text(s + "</function>\n");
                emit_markup("</tool_call>");
            }
            emit_tok(im_end);
            emit_text("\n");
        } else if (role == "tool") {
            emit_tok(im_start);
            emit_text("tool\n");
            emit_content(m);
            emit_text("\n");
            emit_tok(im_end);
            emit_text("\n");
        } else {
            throw std::runtime_error("chat: unexpected message role '" + m.role + "'");
        }
    }

    if (opts.add_generation_prompt) {
        out.gen_prompt_begin = (int) ids.size();
        emit_tok(im_start);
        emit_text("assistant\n");
        emit_tok(think_open);
        if (effort == "off") emit_tok(think_close);
    }
    return out;
}

} // namespace

// Inkling 2 chat template (hand-coded from the GGUF's jinja):
//   [<|message_system|>tool_declare<|content_xml|>[{spec},...]<|end_message|>]
//   [<|message_system|><|content_text|>{system}<|end_message|>]
//   <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>   (before the first non-system turn)
//   <|message_user|><|content_text|>{content}<|end_message|>
//   <|message_model|>[<|content_thinking|>{reasoning}<|end_message|><|message_model|>]<|content_text|>{content}<|end_message|><|content_model_end_sampling|>
// Every content part is a block of its own, under the message's header:
//   <|message_user|><|content_image|><|unused_200054|>xN<|end_message|>
//   <|message_model|>{tool}<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>
//   <|message_tool|>{tool}<|content_text|>{result}<|end_message|>
// There is no generation prompt: the model opens its own <|message_model|>.
// Reasoning off is "Thinking effort level: 0".
ChatPrompt build_inkling_prompt(const Tokenizer & tok,
                                const std::vector<ChatMessage> & messages,
                                const ChatPromptOptions & opts) {
    ChatPrompt out;
    auto & ids = out.ids;
    auto sp = [&](const char * name) {
        const int32_t id = tok.token_to_id(name);
        if (id < 0) throw std::runtime_error(std::string("chat: inkling2 vocabulary lacks ") + name);
        ids.push_back(id);
    };
    auto text = [&](const std::string & s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, false, false);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    auto role_tok = [&](const std::string & r) -> const char * {
        if (r == "user")      return "<|message_user|>";
        if (r == "assistant") return "<|message_model|>";
        if (r == "system")    return "<|message_system|>";
        if (r == "tool")      return "<|message_tool|>";
        throw std::runtime_error("chat: unknown role " + r);
    };
    if (!opts.tools_json.empty()) {
        std::string list = "[";
        for (size_t i = 0; i < opts.tools_json.size(); ++i) {
            if (i) list += ',';
            list += opts.tools_json[i];
        }
        sp("<|message_system|>"); text("tool_declare"); sp("<|content_xml|>");
        text(list + "]");
        sp("<|end_message|>");
    }
    bool effort_done = false;
    auto effort = [&]() {
        sp("<|message_system|>"); sp("<|content_text|>");
        text(std::string("Thinking effort level: ") + (opts.reasoning ? "0.9" : "0"));
        sp("<|end_message|>");
        effort_done = true;
    };
    for (const auto & m : messages) {
        if (!effort_done && m.role != "system") effort();
        const char * role = role_tok(m.role);
        const bool named = m.role == "tool" || m.role == "assistant";
        auto header = [&]() { sp(role); if (named) text(m.name); };
        std::string content = m.content, reasoning = m.reasoning_content;
        bool by_part = !m.parts.empty();
        if (m.role == "assistant") {
            // A reply stored with its <think> block inline. Only a leading block
            // without a reasoning_content is one: "</think>" can be plain text.
            const std::string flat = flat_text(m);
            const size_t c = flat.find("</think>");
            if (reasoning.empty() && !has_image(m) && flat.compare(0, 7, "<think>") == 0 && c != std::string::npos) {
                reasoning = flat.substr(7, c - 7);
                content   = flat.substr(c + 8);
                by_part   = false;
            }
            if (opts.preserve_thinking && !reasoning.empty()) {
                header(); sp("<|content_thinking|>"); text(reasoning); sp("<|end_message|>");
            }
        }
        auto text_block = [&](const std::string & s) {
            header(); sp("<|content_text|>"); text(s); sp("<|end_message|>");
        };
        if (by_part) {
            for (const auto & part : m.parts) {
                if (part.kind == ContentPart::Kind::Text) { text_block(part.text); continue; }
                if (m.role != "user" && m.role != "tool")
                    throw std::runtime_error("chat: image content is only supported for user and tool messages");
                const int i = part.image_index;
                if (i < 0 || i >= (int) opts.image_tokens.size())
                    throw std::runtime_error("chat: inkling2 needs the token count of every image");
                const int32_t pad = tok.token_to_id("<|unused_200054|>");
                if (pad < 0) throw std::runtime_error("chat: inkling2 vocabulary lacks <|unused_200054|>");
                header(); sp("<|content_image|>");
                const int n = opts.image_tokens[(size_t) i];
                out.image_spans.push_back({ (int) ids.size(), n, i });
                ids.insert(ids.end(), (size_t) n, pad);
                sp("<|end_message|>");
            }
        } else if (!m.no_content) {
            // an empty reply next to a call or a reasoning block has no text block
            const bool other_blocks = m.role == "assistant" && (!m.tool_calls.empty() || !reasoning.empty());
            if (!content.empty() || !other_blocks) text_block(content);
        }
        if (m.role == "assistant") {
            for (const auto & call : m.tool_calls) {
                if (call.json_body.empty()) throw std::runtime_error("chat: inkling2 needs tool calls as JSON");
                sp(role); text(call.name); sp("<|content_invoke_tool_json|>");
                text(call.json_body);
                sp("<|end_message|>");
            }
            sp("<|content_model_end_sampling|>");
        }
    }
    if (!effort_done) effort();
    if (opts.add_generation_prompt) out.gen_prompt_begin = (int) ids.size();
    return out;
}

// Mistral (tekken vocabulary, e.g. NemoChonk) chat template:
//   <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][{tool}, {tool}][/AVAILABLE_TOOLS]      before the first user turn
//   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
//   [INST]U[/INST][THINK]R[/THINK]C[TOOL_CALLS]name[ARGS]{json}</s>
//   [TOOL_RESULTS]T[/TOOL_RESULTS]
// Messages of one role in a row share one [INST] (joined by a blank line), as
// in the template. There is no generation prompt: the reply follows [/INST],
// and the model opens [THINK] itself. Effort is low, high or max -- there is
// no "off", so a request without reasoning gets low.
ChatPrompt build_mistral_prompt(const Tokenizer & tok,
                                const std::vector<ChatMessage> & messages,
                                const ChatPromptOptions & opts) {
    ChatPrompt out;
    // Markers are control tokens; everything between them is plain text, so a
    // message that spells "[INST]" stays text. Control tokens split the text
    // anyway, so encoding the pieces apart gives the same ids.
    auto mark = [&](const char * name) {
        const int32_t id = tok.token_to_id(name);
        if (id < 0) throw std::runtime_error(std::string("chat: Mistral vocabulary lacks ") + name);
        out.ids.push_back(id);
    };
    auto text = [&](const std::string & s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, false, false);
        out.ids.insert(out.ids.end(), v.begin(), v.end());
    };
    auto json_str = [](const std::string & s) {
        std::string o = "\"";
        for (unsigned char c : s) {
            switch (c) {
                case '"':  o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n";  break;
                case '\r': o += "\\r";  break;
                case '\t': o += "\\t";  break;
                default:
                    if (c < 0x20) { char e[8]; snprintf(e, sizeof(e), "\\u%04x", c); o += e; }
                    else o += (char) c;
            }
        }
        return o + "\"";
    };
    auto args_json = [&](const ToolCall & c) {
        std::string o = "{";
        for (size_t i = 0; i < c.arguments.size(); ++i) {
            if (i) o += ", ";
            const std::string & v = c.arguments[i].second;
            // values are raw text for strings and JSON otherwise; a value that
            // does not start like JSON is a string
            const bool is_json = !v.empty() && (v[0] == '{' || v[0] == '[' || v[0] == '-' || isdigit((unsigned char) v[0]) ||
                                  v == "true" || v == "false" || v == "null");
            o += json_str(c.arguments[i].first) + ": " + (is_json ? v : json_str(v));
        }
        return o + "}";
    };

    std::string effort = opts.effort;
    if (effort == "xhigh") effort = "max";
    if (effort.empty() || effort == "off") effort = opts.reasoning && effort != "off" ? "high" : "low";
    if (effort != "low" && effort != "high" && effort != "max")
        throw std::runtime_error("chat: reasoning effort must be low, high or max");

    if (tok.chat_wants_bos() && tok.bos() >= 0) out.ids.push_back(tok.bos());
    bool first_user = true;
    bool had_text = false;   // the template's ns.text
    std::vector<const ToolCall *> calls;
    for (size_t i = 0; i < messages.size(); ++i) {
        const ChatMessage & m = messages[i];
        const bool first = i == 0 || messages[i - 1].role != m.role;
        const bool last  = i + 1 == messages.size() || messages[i + 1].role != m.role;
        if (first || m.role == "system") had_text = false;
        // the template's content(): a blank line between the texts of
        // consecutive messages of one role; an image is its embeddings (a run
        // of [IMG] placeholders the caller overrides) and then [IMG_END]
        auto body = [&]() {
            std::string sep = had_text ? "\n\n" : "";
            if (m.parts.empty()) {
                if (!m.content.empty()) { text(sep + m.content); had_text = true; }
                return;
            }
            for (const auto & p : m.parts) {
                if (p.kind == ContentPart::Kind::Text) {
                    if (p.text.empty()) continue;
                    text(sep + p.text);
                    sep = "";
                    had_text = true;
                    continue;
                }
                if (m.role != "user" && m.role != "tool")
                    throw std::runtime_error("chat: image content is only supported for user and tool messages");
                const int i = p.image_index;
                if (i < 0 || i >= (int) opts.image_tokens.size())
                    throw std::runtime_error("chat: the token count of every image is needed");
                const int n = opts.image_tokens[(size_t) i];
                out.image_spans.push_back({ (int) out.ids.size(), n, i });
                out.ids.insert(out.ids.end(), (size_t) n, tok.token_to_id("[IMG]"));
                mark("[IMG_END]");
                sep = "";
                had_text = false;
            }
        };
        if (m.role == "system") {
            mark("[SYSTEM_PROMPT]"); body(); mark("[/SYSTEM_PROMPT]");
        } else if (m.role == "user") {
            if (first_user) {
                first_user = false;
                if (!opts.tools_json.empty()) {
                    std::string list = "[";
                    for (size_t t = 0; t < opts.tools_json.size(); ++t)
                        list += (t ? ", " : "") + opts.tools_json[t];
                    mark("[AVAILABLE_TOOLS]"); text(list + "]"); mark("[/AVAILABLE_TOOLS]");
                }
                mark("[MODEL_SETTINGS]");
                text("{\"reasoning_effort\": \"" + effort + "\"}");
                mark("[/MODEL_SETTINGS]");
            }
            if (first) mark("[INST]");
            body();
            if (last) mark("[/INST]");
        } else if (m.role == "assistant") {
            std::string content = m.parts.empty() ? m.content : flat_text(m), reasoning = m.reasoning_content;
            const size_t c = content.find("</think>");
            if (reasoning.empty() && content.compare(0, 7, "<think>") == 0 && c != std::string::npos) {
                reasoning = content.substr(7, c - 7);
                content   = content.substr(c + 8);
            }
            if (!reasoning.empty()) { mark("[THINK]"); text(reasoning); mark("[/THINK]"); had_text = false; }
            if (!content.empty()) { text((had_text ? "\n\n" : "") + content); had_text = true; }
            if (first) calls.clear();
            for (const auto & tc : m.tool_calls) calls.push_back(&tc);
            if (last) {
                for (const ToolCall * tc : calls) {
                    mark("[TOOL_CALLS]"); text(tc->name); mark("[ARGS]");
                    text(tc->json_body.empty() ? args_json(*tc) : tc->json_body);
                }
                out.ids.push_back(tok.eos());
            }
        } else if (m.role == "tool") {
            // tool results take fresh content state each (namespace(text=false))
            had_text = false;
            mark("[TOOL_RESULTS]"); body(); mark("[/TOOL_RESULTS]");
            if (last) calls.clear();
        } else {
            throw std::runtime_error("chat: unsupported role " + m.role);
        }
    }
    if (opts.add_generation_prompt) out.gen_prompt_begin = (int) out.ids.size();
    return out;
}

ChatFormat chat_format(const Tokenizer & tok) {
    ChatFormat f;
    if (tok.mistral_chat()) {
        f.mistral    = true;
        f.tool_open  = "[TOOL_CALLS]";
        f.tool_close = "";
        return f;
    }
    if (tok.token_to_id("<|message_model|>") >= 0 && tok.token_to_id("<|content_thinking|>") >= 0) {
        f.inkling = true;
        return f;
    }
    if (tok.token_to_id("<|tool_call_start|>") >= 0 && tok.token_to_id("<|im_start|>") >= 0) {
        f.lfm2       = true;
        f.tool_open  = "<|tool_call_start|>";
        f.tool_close = "<|tool_call_end|>";
    }
    return f;
}

ReplyDecoder::ReplyDecoder(const Tokenizer & tok) : tok_(tok) {
    model_ = tok.token_to_id("<|message_model|>");
    think_ = tok.token_to_id("<|content_thinking|>");
    text_  = tok.token_to_id("<|content_text|>");
    tool_  = tok.token_to_id("<|content_invoke_tool_json|>");
    end_   = tok.token_to_id("<|end_message|>");
}

void ReplyDecoder::add(int32_t t, std::string & reasoning_out, std::string & content_out) {
    auto header_is_text = [&]() {
        block_ = Block::Text;
        content_    += header_;
        content_out += header_;
        header_.clear();
    };
    if (t == model_) { block_ = Block::Header; header_.clear(); return; }
    if (t == think_) { block_ = Block::Thinking; return; }
    if (t == text_)  { block_ = Block::Text;     return; }
    if (t == tool_)  { block_ = Block::Call; calls_.emplace_back(); return; }
    if (t == end_) {
        if (block_ == Block::Header) header_is_text();
        block_ = Block::Text;
        return;
    }
    const std::string s = tok_.decode(t);
    if (block_ == Block::Header) {         // the tool's name, repeated in the JSON
        const size_t MAX_TOOL_NAME = 128;  // bytes
        header_ += s;
        if (header_.size() > MAX_TOOL_NAME || header_.find_first_of(" \t\r\n") != std::string::npos)
            header_is_text();
        return;
    }
    switch (block_) {
        case Block::Thinking: reasoning_ += s; reasoning_out += s; break;
        case Block::Text:     content_   += s; content_out   += s; break;
        case Block::Call:     calls_.back() += s; break;
        case Block::Header:   break;
    }
}

ChatPrompt build_qwen_prompt(const Tokenizer & tok,
                             const std::vector<ChatMessage> & messages,
                             const ChatPromptOptions & opts) {
    if (chat_format(tok).lfm2) return build_lfm2_prompt(tok, messages, opts);
    if (chat_format(tok).inkling) return build_inkling_prompt(tok, messages, opts);
    if (chat_format(tok).mistral) return build_mistral_prompt(tok, messages, opts);
    if (tok.qwen4_chat()) return build_qwen4_prompt(tok, messages, opts);

    const int32_t im_start    = tok.token_to_id("<|im_start|>");
    const int32_t im_end      = tok.token_to_id("<|im_end|>");
    const int32_t think_open  = tok.token_to_id("<think>");
    const int32_t think_close = tok.token_to_id("</think>");
    // Image placeholders: Qwen wraps the run in <|vision_start|>/<|vision_end|>,
    // step35 in <im_start>/<im_end> with <im_patch> as the repeated token. The
    // emission below is the same shape either way, so only the ids differ.
    int32_t vis_start = tok.token_to_id("<|vision_start|>");
    int32_t vis_end   = tok.token_to_id("<|vision_end|>");
    int32_t image_pad = tok.token_to_id("<|image_pad|>");
    if (image_pad < 0) {
        vis_start = tok.token_to_id("<im_start>");
        vis_end   = tok.token_to_id("<im_end>");
        image_pad = tok.token_to_id("<im_patch>");
    }

    ChatPrompt out;
    auto & ids = out.ids;
    auto emit_text = [&](const std::string & s) {
        if (s.empty()) return;
        const auto v = tok.encode(s, /*add_bos=*/false, /*parse_special=*/false);
        ids.insert(ids.end(), v.begin(), v.end());
    };
    auto emit_tok = [&](int32_t t) { ids.push_back(t); };

    // Models that set tokenizer.ggml.add_bos_token (step35) or whose template
    // opens with bos_token (lfm2) want it in front of the whole conversation,
    // not per message. The Qwen models do neither.
    if (tok.chat_wants_bos() && tok.bos() >= 0) emit_tok(tok.bos());

    // ---- fallback: base model without ChatML specials (text only) ----
    if (im_start < 0 || im_end < 0) {
        for (const auto & m : messages) {
            if (has_image(m)) throw std::runtime_error("chat: model has no ChatML/vision tokens");
            emit_text(m.role + ": " + flat_text(m) + "\n");
        }
        if (opts.add_generation_prompt) {
            out.gen_prompt_begin = (int) ids.size();
            emit_text("assistant: ");
        }
        return out;
    }

    int image_counter = 0;

    // Render a user/system message's content (text + image parts). Applies the
    // template's |trim at the string edges (leading edge of the first text part,
    // trailing edge of the last).
    auto emit_content = [&](const ChatMessage & m, bool is_system) {
        struct Seg { bool is_text; std::string s; int img = -1; };
        std::vector<Seg> segs;
        if (m.parts.empty()) {
            segs.push_back({ true, m.content, -1 });
        } else {
            for (const auto & p : m.parts) {
                if (p.kind == ContentPart::Kind::Text) {
                    segs.push_back({ true, p.text, -1 });
                } else {
                    if (is_system) throw std::runtime_error("chat: system message cannot contain images");
                    if (vis_start < 0 || image_pad < 0 || vis_end < 0)
                        throw std::runtime_error("chat: model has no vision tokens (<|image_pad|>)");
                    ++image_counter;
                    if (opts.add_vision_id)
                        segs.push_back({ true, "Picture " + std::to_string(image_counter) + ": ", -1 });
                    segs.push_back({ false, "", p.image_index });
                }
            }
        }
        if (!segs.empty() && segs.front().is_text) segs.front().s = ltrim_ws(segs.front().s);
        if (!segs.empty() && segs.back().is_text)  segs.back().s  = rtrim_ws(segs.back().s);
        for (const auto & sg : segs) {
            if (sg.is_text) {
                emit_text(sg.s);
            } else {
                emit_tok(vis_start);
                ChatPrompt::ImageSpan span;
                span.first = (int) ids.size();
                span.count = opts.n_image_tokens > 0 ? opts.n_image_tokens : 1;
                span.image_index = sg.img;
                for (int r = 0; r < span.count; ++r) emit_tok(image_pad);
                out.image_spans.push_back(span);
                emit_tok(vis_end);
            }
        }
    };

    // ---- system header (with optional tools block) ----
    size_t msg_begin = 0;
    const bool has_system = !messages.empty() && messages[0].role == "system";
    if (has_system && has_image(messages[0]))
        throw std::runtime_error("chat: system message cannot contain images");
    if (!opts.tools_json.empty()) {
        emit_tok(im_start);
        emit_text("system\n");
        emit_text("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (const auto & t : opts.tools_json) emit_text("\n" + t);
        emit_text("\n</tools>");
        emit_text(TOOL_INSTRUCTIONS);
        if (has_system) {
            const std::string c = trim_ws(flat_text(messages[0]));
            if (!c.empty()) emit_text("\n\n" + c);
            msg_begin = 1;
        }
        emit_tok(im_end);
        emit_text("\n");
    } else if (has_system) {
        emit_tok(im_start);
        emit_text("system\n" + trim_ws(flat_text(messages[0])));
        emit_tok(im_end);
        emit_text("\n");
        msg_begin = 1;
    }

    // ---- last "real" user query index (tool responses don't count) ----
    // Past assistant turns keep their <think> block only after this index.
    int last_query_index = (int) messages.size() - 1;
    for (int i = (int) messages.size() - 1; i >= 0; --i) {
        if (messages[i].role != "user") continue;
        const std::string c = trim_ws(flat_text(messages[i]));
        if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
            last_query_index = i;
            break;
        }
    }

    // ---- main message loop ----
    for (size_t i = msg_begin; i < messages.size(); ++i) {
        const auto & m = messages[i];
        if (m.role == "system") {
            throw std::runtime_error("chat: system message must be at the beginning");
        } else if (m.role == "user") {
            emit_tok(im_start);
            emit_text("user\n");
            emit_content(m, false);
            emit_tok(im_end);
            emit_text("\n");
        } else if (m.role == "assistant") {
            if (has_image(m)) throw std::runtime_error("chat: assistant message cannot contain images");
            std::string content = trim_ws(flat_text(m));
            std::string reasoning;
            if (m.has_reasoning) {
                reasoning = m.reasoning_content;
            } else if (content.find("</think>") != std::string::npos) {
                // reasoning = before first </think> (inside the last <think>),
                // content = after the last </think>
                std::string head = content.substr(0, content.find("</think>"));
                while (!head.empty() && head.back() == '\n') head.pop_back();
                const size_t o = head.rfind("<think>");
                if (o != std::string::npos) head = head.substr(o + 7);
                while (!head.empty() && head.front() == '\n') head.erase(0, 1);
                reasoning = head;
                content = content.substr(content.rfind("</think>") + 8);
                while (!content.empty() && content.front() == '\n') content.erase(0, 1);
            }
            reasoning = trim_ws(reasoning);

            emit_tok(im_start);
            // Official template: turns after the last user query always carry a
            // <think> block (empty if the client dropped the reasoning); older
            // turns lose it. preserve_thinking additionally keeps *non-empty*
            // reasoning on older turns so a history that echoes reasoning back
            // re-tokenizes identically to what was generated (prefix cache hit).
            // An empty block on older turns would deviate from the template for
            // clients that never echo reasoning (e.g. OpenCode), so it is not kept.
            const bool keep_think =
                ((int) i > last_query_index ||
                 (opts.preserve_thinking && !reasoning.empty())) &&
                think_open >= 0 && think_close >= 0;
            if (keep_think) {
                emit_text("assistant\n");
                emit_tok(think_open);
                emit_text("\n" + reasoning + "\n");
                emit_tok(think_close);
                emit_text("\n\n" + content);
            } else {
                emit_text("assistant\n" + content);
            }
            for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                const auto & tc = m.tool_calls[k];
                if (k == 0 && content.empty()) emit_text("<tool_call>\n<function=" + tc.name + ">\n");
                else if (k == 0)               emit_text("\n\n<tool_call>\n<function=" + tc.name + ">\n");
                else                           emit_text("\n<tool_call>\n<function=" + tc.name + ">\n");
                for (const auto & arg : tc.arguments)
                    emit_text("<parameter=" + arg.first + ">\n" + arg.second + "\n</parameter>\n");
                emit_text("</function>\n</tool_call>");
            }
            emit_tok(im_end);
            emit_text("\n");
        } else if (m.role == "tool") {
            const bool prev_tool = i > msg_begin && messages[i-1].role == "tool";
            const bool next_tool = i + 1 < messages.size() && messages[i+1].role == "tool";
            if (!prev_tool) {
                emit_tok(im_start);
                emit_text("user");
            }
            emit_text("\n<tool_response>\n" + trim_ws(flat_text(m)) + "\n</tool_response>");
            if (!next_tool) {
                emit_tok(im_end);
                emit_text("\n");
            }
        } else {
            throw std::runtime_error("chat: unexpected message role '" + m.role + "'");
        }
    }

    // ---- generation prompt ----
    if (opts.add_generation_prompt) {
        out.gen_prompt_begin = (int) ids.size();
        emit_tok(im_start);
        emit_text("assistant\n");
        if (think_open >= 0) {
            if (!opts.reasoning && think_close >= 0) {
                emit_tok(think_open);
                emit_text("\n\n");
                emit_tok(think_close);
                emit_text("\n\n");
            } else {
                emit_tok(think_open);
                emit_text("\n");
            }
        }
    }
    return out;
}

} // namespace questwend
