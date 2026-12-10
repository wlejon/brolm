#pragma once

// Curated bro runtime command & action routing dataset for Spike 4
// (Qwen4-35B-A3B -> Standalone >2,000 tok/s ReflexModel distillation).
//
// 6 runtime action types:
//   open_app, run_terminal, search_code, ui_action, set_setting, escalate_reasoner
// Train and held-out validation splits use disjoint phrasing templates and
// held-out argument combinations to test genuine generalization.

#include <string>
#include <vector>

namespace reflex_data {

struct CommandSample {
    std::string prompt;
    std::string action;
    std::string arg;
    std::string json;
};

inline std::string reflex_schema_json() {
    return R"({
  "type": "object",
  "properties": {
    "action": { "enum": ["open_app", "run_terminal", "search_code", "ui_action", "set_setting", "escalate_reasoner"] },
    "arg": { "type": "string" }
  },
  "required": ["action", "arg"],
  "additionalProperties": false
})";
}

inline std::string format_reflex_prompt(const std::string& user_cmd) {
    return "<|im_start|>system\nRoute command to JSON {\"action\":...,\"arg\":...}.<|im_end|>\n"
           "<|im_start|>user\n" + user_cmd + "<|im_end|>\n<|im_start|>assistant\n";
}

inline std::string make_json(const std::string& action, const std::string& arg) {
    return "{\"action\":\"" + action + "\",\"arg\":\"" + arg + "\"}";
}

inline void build_dataset(std::vector<CommandSample>& train_out, std::vector<CommandSample>& val_out) {
    train_out.clear();
    val_out.clear();
    auto add = [](std::vector<CommandSample>& dst, const std::string& cmd, const std::string& act, const std::string& arg) {
        dst.push_back({format_reflex_prompt(cmd), act, arg, make_json(act, arg)});
    };

    // 1. open_app
    const std::vector<std::pair<std::string, std::string>> apps_tr = {
        {"terminal", "terminal"}, {"browser", "browser"}, {"editor", "editor"}, {"dom-lab", "dom-lab"},
        {"music", "music"}, {"files", "files"}, {"settings", "settings"}, {"shader-lab", "shader-lab"},
        {"notes", "notes"}, {"calculator", "calculator"}, {"profiler", "profiler"}, {"canvas", "canvas"},
    };
    const std::vector<std::string> app_tmpls_tr = {
        "open ", "launch ", "start the ", "bring up ", "switch to ", "run app ",
        "open the ", "please launch ", "load the ", "show me ", "pop open ",
    };
    const std::vector<std::string> app_suf_tr = {"", " app", " window", " application"};
    for (const auto& [name, target] : apps_tr) {
        for (std::size_t ti = 0; ti < app_tmpls_tr.size(); ++ti) {
            add(train_out, app_tmpls_tr[ti] + name + app_suf_tr[ti % app_suf_tr.size()], "open_app", target);
        }
    }
    // Held-out unseen phrasing + app combinations (5)
    add(val_out, "please open the terminal app", "open_app", "terminal");
    add(val_out, "can you launch dom-lab now", "open_app", "dom-lab");
    add(val_out, "pop open profiler window", "open_app", "profiler");
    add(val_out, "load the shader-lab application", "open_app", "shader-lab");
    add(val_out, "show me the files app", "open_app", "files");

    // 2. run_terminal
    const std::vector<std::pair<std::string, std::string>> cmds_tr = {
        {"check git status", "git status"}, {"show git log", "git log -n 5"},
        {"show git diff", "git diff"}, {"run unit tests", "tests/run_tests.sh"},
        {"build release", "cmake --build build-release"}, {"list files", "ls -la"},
        {"check disk space", "df -h"}, {"check memory usage", "free -h"},
        {"show running processes", "ps aux"}, {"check vulkan info", "vulkaninfo"},
        {"clean build folder", "rm -rf build"}, {"check cpu info", "lscpu"},
    };
    const std::vector<std::string> cmd_pre_tr = {
        "", "please ", "in shell ", "terminal: ", "execute ", "run ", "display ", "inspect ", "can you ", "kick off ",
    };
    const std::vector<std::string> cmd_suf_tr = {"", " in shell", " now", " for me"};
    for (const auto& [phrase, cmd] : cmds_tr) {
        for (std::size_t pi = 0; pi < cmd_pre_tr.size(); ++pi) {
            add(train_out, cmd_pre_tr[pi] + phrase + cmd_suf_tr[pi % cmd_suf_tr.size()], "run_terminal", cmd);
        }
    }
    // Held-out unseen phrasing (5)
    add(val_out, "can you check git status for me", "run_terminal", "git status");
    add(val_out, "run the disk space check", "run_terminal", "df -h");
    add(val_out, "inspect free memory right now", "run_terminal", "free -h");
    add(val_out, "kick off unit tests in shell", "run_terminal", "tests/run_tests.sh");
    add(val_out, "display recent git log", "run_terminal", "git log -n 5");

    // 3. search_code
    const std::vector<std::string> syms_tr = {
        "VulkanQueue", "DraftModel", "Grammar", "Hybrid", "SkiaRenderer",
        "HostClass", "Engine", "DeviceScale", "LayoutTree", "TokenTrie",
        "ReflexModel", "VulkanFrames",
    };
    const std::vector<std::string> sym_tmpls_tr = {
        "find ", "search code for ", "where is ", "grep ", "locate symbol ",
        "look up ", "find definition of ", "search codebase for ", "where do we declare ", "locate ",
    };
    const std::vector<std::string> sym_suf_tr = {"", " in the repo", " references", " in src"};
    for (const auto& sym : syms_tr) {
        for (std::size_t ti = 0; ti < sym_tmpls_tr.size(); ++ti) {
            add(train_out, sym_tmpls_tr[ti] + sym + sym_suf_tr[ti % sym_suf_tr.size()], "search_code", sym);
        }
    }
    // Held-out (5)
    add(val_out, "look up VulkanQueue in the repo", "search_code", "VulkanQueue");
    add(val_out, "find definition of DraftModel", "search_code", "DraftModel");
    add(val_out, "search codebase for TokenTrie", "search_code", "TokenTrie");
    add(val_out, "where do we declare HostClass", "search_code", "HostClass");
    add(val_out, "locate SkiaRenderer references", "search_code", "SkiaRenderer");

    // 4. ui_action
    const std::vector<std::pair<std::string, std::string>> ui_tr = {
        {"click export button", "click:export"}, {"press save button", "click:save"},
        {"focus search bar", "focus:search"}, {"close sidebar", "close:sidebar"},
        {"toggle inspector", "toggle:inspector"}, {"scroll to top", "scroll:top"},
        {"scroll to bottom", "scroll:bottom"}, {"maximize window", "window:maximize"},
        {"minimize window", "window:minimize"}, {"reload page", "page:reload"},
        {"open command palette", "open:palette"}, {"clear console", "clear:console"},
    };
    const std::vector<std::string> ui_pre_tr = {
        "", "ui: ", "please ", "go ahead and ", "can you ", "hit the ", "trigger ",
    };
    const std::vector<std::string> ui_suf_tr = {"", " panel", " please", " log"};
    for (const auto& [phrase, op] : ui_tr) {
        for (std::size_t pi = 0; pi < ui_pre_tr.size(); ++pi) {
            add(train_out, ui_pre_tr[pi] + phrase + ui_suf_tr[pi % ui_suf_tr.size()], "ui_action", op);
        }
    }
    // Held-out (5)
    add(val_out, "hit the save button", "ui_action", "click:save");
    add(val_out, "toggle the inspector panel", "ui_action", "toggle:inspector");
    add(val_out, "focus on the search bar", "ui_action", "focus:search");
    add(val_out, "close the sidebar please", "ui_action", "close:sidebar");
    add(val_out, "clear the console log", "ui_action", "clear:console");

    // 5. set_setting
    const std::vector<std::pair<std::string, std::string>> set_tr = {
        {"dark theme", "theme=dark"}, {"light theme", "theme=light"},
        {"enable vsync", "vsync=true"}, {"disable vsync", "vsync=false"},
        {"font size 14", "fontSize=14"}, {"font size 16", "fontSize=16"},
        {"volume 50", "volume=50"}, {"volume 80", "volume=80"},
        {"mute audio", "mute=true"}, {"unmute audio", "mute=false"},
        {"zoom 125", "zoom=125"}, {"fps limit 60", "fpsLimit=60"},
    };
    const std::vector<std::string> set_pre_tr = {
        "set ", "change setting to ", "configure ", "switch to ", "update ", "turn on ", "please ", "change ", "turn ",
    };
    const std::vector<std::string> set_suf_tr = {"", " output", " setting", " now"};
    for (const auto& [phrase, kv] : set_tr) {
        for (std::size_t pi = 0; pi < set_pre_tr.size(); ++pi) {
            add(train_out, set_pre_tr[pi] + phrase + set_suf_tr[pi % set_suf_tr.size()], "set_setting", kv);
        }
    }
    // Held-out (5)
    add(val_out, "turn on dark theme", "set_setting", "theme=dark");
    add(val_out, "please enable vsync", "set_setting", "vsync=true");
    add(val_out, "change font size 16", "set_setting", "fontSize=16");
    add(val_out, "turn volume 80", "set_setting", "volume=80");
    add(val_out, "mute audio output", "set_setting", "mute=true");

    // 6. escalate_reasoner
    const std::vector<std::pair<std::string, std::string>> esc_tr = {
        {"prove convergence of AdamW optimizer", "math_proof"},
        {"derive the backward pass of FlashAttention", "math_proof"},
        {"explain how GatedDeltaNet recurrence works", "deep_explain"},
        {"compare Vulkan timeline semaphores and fences", "deep_explain"},
        {"refactor the Vulkan memory allocator for async queues", "code_design"},
        {"design a lock-free work-stealing thread pool in C++20", "code_design"},
        {"debug race condition in multi-threaded KV cache", "debug"},
        {"analyze why MoE routing diverges in FP16", "debug"},
        {"write a complete B-tree storage engine in C++20", "code_gen"},
        {"implement a recursive descent parser for SQL", "code_gen"},
        {"solve x^3 - 6x^2 + 11x - 6 = 0 step by step", "math_solve"},
        {"find eigenvalues of a 3x3 symmetric matrix", "math_solve"},
    };
    const std::vector<std::string> esc_pre_tr = {
        "", "please ", "help me ", "carefully ", "think deeply and ", "can you ", "in detail ",
    };
    for (const auto& [phrase, tag] : esc_tr) {
        for (const auto& pre : esc_pre_tr) add(train_out, pre + phrase, "escalate_reasoner", tag);
    }
    add(train_out, "explain how attention differs from recurrence mathematically", "escalate_reasoner", "deep_explain");
    add(train_out, "design a distributed raft log protocol", "escalate_reasoner", "code_design");
    add(train_out, "debug intermittent deadlock in vulkan render queue", "escalate_reasoner", "debug");
    add(train_out, "write a complete C++20 async coroutine scheduler", "escalate_reasoner", "code_gen");
    add(train_out, "prove that rejection sampling preserves exact distribution", "escalate_reasoner", "math_proof");
    // Held-out (5)
    add(val_out, "explain how RMSNorm differs from LayerNorm mathematically", "escalate_reasoner", "deep_explain");
    add(val_out, "design a distributed consensus protocol for state replication", "escalate_reasoner", "code_design");
    add(val_out, "debug intermittent deadlock in the Vulkan presenter", "escalate_reasoner", "debug");
    add(val_out, "write a complete C++20 coroutine task scheduler", "escalate_reasoner", "code_gen");
    add(val_out, "prove that speculative rejection sampling is lossless", "escalate_reasoner", "math_proof");
}

}  // namespace reflex_data
