// Standalone tokenizer tool: encodes text with the questwend tokenizer and
// prints one token id per line. Used to cross-check tokenization against
// llama.cpp (`llama-tokenize -m model.gguf --file f --ids --no-bos`).
//
//   qw-tokenize -m model.gguf [-f textfile]     (default: read stdin)
//   qw-tokenize -m model.gguf -d [-f idsfile]   decode ids (one per line) to text

#include "chat.h"
#include "model.h"
#include "tokenizer.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace questwend;

int main(int argc, char ** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);   // no \n -> \r\n translation
    _setmode(_fileno(stdin),  _O_BINARY);
#endif
    std::string model_path, file, chat_user, conv_effort;
    bool decode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if      (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-f" && i + 1 < argc) file = argv[++i];
        else if (a == "-d") decode = true;
        else if (a == "-c" && i + 1 < argc) chat_user = argv[++i];   // one user turn, chat template
        else if (a == "-t" && i + 1 < argc) conv_effort = argv[++i]; // the fixed conversation below
    }
    if (model_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf [-f textfile | -c \"user message\"]\n", argv[0]);
        return 1;
    }
    std::string text;
    if (chat_user.empty() && conv_effort.empty()) {
        FILE * in = file.empty() ? stdin : fopen(file.c_str(), "rb");
        if (!in) { fprintf(stderr, "cannot open %s\n", file.c_str()); return 1; }
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), in)) > 0) text.append(buf, n);
        if (!file.empty()) fclose(in);
    }
    auto model = Model::load(model_path);   // metadata only; weights stay on disk
    Tokenizer tok(model->vocab());
    if (!chat_user.empty()) {
        // One user turn through the chat template, so the ids can be diffed
        // against llama-cli --verbose-prompt on the same model.
        ChatMessage m; m.role = "user"; m.content = chat_user;
        for (int32_t id : build_qwen_prompt(tok, { m }).ids) printf("%d\n", id);
        return 0;
    }
    if (!conv_effort.empty()) {
        // A fixed multi-turn conversation with a tool round trip, so the chat
        // template can be diffed against the GGUF's jinja (tests/qwen4/check_chat.py
        // renders the same one). The argument is the reasoning effort.
        auto msg = [](const char * role, const char * content) {
            ChatMessage m; m.role = role; m.content = content; return m;
        };
        std::vector<ChatMessage> conv;
        conv.push_back(msg("system", "You are a helpful assistant.\n"));
        conv.push_back(msg("user", "  What's the weather in Tokyo?  "));
        ChatMessage a = msg("assistant", "\nLet me check.\n");
        a.has_reasoning = true;
        a.reasoning_content = "\nThe user wants the weather.\n";
        ToolCall tc; tc.name = "get_weather";
        tc.arguments = { { "city", "Tokyo" }, { "days", "3" } };
        a.tool_calls.push_back(tc);
        conv.push_back(a);
        conv.push_back(msg("tool", "{\"temp\": 21}"));
        ChatMessage a2 = msg("assistant", "It is 21 degrees.");
        a2.has_reasoning = true;
        a2.reasoning_content = "Got it.";
        conv.push_back(a2);
        conv.push_back(msg("user", "ありがとう"));
        ChatPromptOptions o;
        o.effort = conv_effort;
        o.preserve_thinking = true;
        o.tools_json = { "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{}}}" };
        for (int32_t id : build_qwen_prompt(tok, conv, o).ids) printf("%d\n", id);
        return 0;
    }
    if (decode) {
        std::string out;
        size_t p = 0;
        while (p < text.size()) {
            const int32_t id = (int32_t) strtol(text.c_str() + p, nullptr, 10);
            out += tok.decode(id);
            while (p < text.size() && text[p] != '\n') ++p;
            ++p;
        }
        fwrite(out.data(), 1, out.size(), stdout);
    } else {
        for (int32_t id : tok.encode(text, /*add_bos=*/false)) printf("%d\n", id);
    }
    return 0;
}
