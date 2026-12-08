#!/usr/bin/env python3
"""Diff qwencpp's hand-coded Qwen4 chat template against the GGUF's jinja.

Renders the fixed conversation of `qw-tokenize -t <effort>` with jinja2 from
the template stored in the GGUF, tokenizes that text with qw-tokenize (whose
tokenizer matches llama.cpp's), and compares the ids with what
build_qwen_prompt produced directly.

    python -I tests/qwen4/check_chat.py <model.gguf> [qw-tokenize.exe]

`tojson` is rendered compact here, as the server passes each tool spec through
nlohmann's dump(); HF's tojson would put a space after ',' and ':'.
"""
import json
import os
import subprocess
import sys

import jinja2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_gguf import read_header   # noqa: E402


def main():
    model = sys.argv[1]
    exe = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', '..', 'build', 'Release', 'qw-tokenize.exe')
    kv, _ = read_header(model)
    tmpl = {k: v for k, _t, v, _e in kv}['tokenizer.chat_template']

    env = jinja2.Environment(extensions=['jinja2.ext.loopcontrols'])
    env.filters['tojson'] = lambda x: json.dumps(x, ensure_ascii=False, separators=(',', ':'))

    # jinja2 has no {% generation %}; it only marks spans for training masks
    tmpl = tmpl.replace('{%- generation -%}', '').replace('{%- endgeneration -%}', '')

    def raise_exception(msg):
        raise RuntimeError(msg)

    t = env.from_string(tmpl)
    messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.\n'},
        {'role': 'user', 'content': "  What's the weather in Tokyo?  "},
        {'role': 'assistant', 'content': '\nLet me check.\n', 'reasoning_content': '\nThe user wants the weather.\n',
         'tool_calls': [{'id': 'c1', 'function': {'name': 'get_weather', 'arguments': {'city': 'Tokyo', 'days': 3}}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"temp": 21}'},
        {'role': 'assistant', 'content': 'It is 21 degrees.', 'reasoning_content': 'Got it.'},
        {'role': 'user', 'content': 'ありがとう'},
    ]
    tools = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {}}}]

    ok = True
    for effort in ('high', 'low', 'xhigh', 'off'):
        text = t.render(messages=messages, tools=tools, add_generation_prompt=True,
                        reasoning_effort=effort, raise_exception=raise_exception)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_chat_render.txt')
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
        ref = [int(x) for x in subprocess.run([exe, '-m', model, '-f', path], capture_output=True).stdout.split()]
        ours = [int(x) for x in subprocess.run([exe, '-m', model, '-t', effort], capture_output=True).stdout.split()]
        os.remove(path)
        same = ref == ours
        ok &= same
        print(f'{effort:6s} jinja {len(ref)} tokens, qwencpp {len(ours)}: {"match" if same else "DIFF"}')
        if not same:
            for i, (a, b) in enumerate(zip(ref + [None], ours + [None])):
                if a != b:
                    print('  first diff at', i, ref[max(0, i - 4):i + 6], ours[max(0, i - 4):i + 6])
                    break
            print(repr(text))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
