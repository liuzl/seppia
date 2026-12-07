#include "serve/adapters.h"

#include <algorithm>
#include <string>
#include <utility>

namespace seppia::serve {
namespace {

const std::string* str_at(const Json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

std::string flatten_text_blocks(const Json& content) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return content.is_null() ? std::string{} : content.dump();
    std::string out;
    for (const Json& block : content) {
        if (block.is_string()) {
            out += block.get<std::string>();
            continue;
        }
        if (!block.is_object()) continue;
        const std::string* type = str_at(block, "type");
        if (type && (*type == "text" || *type == "input_text" || *type == "output_text")) {
            if (const std::string* t = str_at(block, "text")) out += *t;
        } else if (type && *type == "image") {
            continue;
        } else if (const std::string* t = str_at(block, "text")) {
            out += *t;
        }
    }
    return out;
}

void convert_anthropic_user_blocks(const Json& blocks, Json& out_messages) {
    Json user_parts = Json::array();
    auto flush_user = [&] {
        if (!user_parts.empty()) {
            out_messages.push_back(Json{{"role", "user"}, {"content", std::move(user_parts)}});
            user_parts = Json::array();
        }
    };

    for (const Json& block : blocks) {
        if (!block.is_object()) {
            if (block.is_string()) user_parts.push_back(Json{{"type", "text"}, {"text", block}});
            continue;
        }
        const std::string* type = str_at(block, "type");
        if (type && *type == "tool_result") {
            const std::string* call_id = str_at(block, "tool_use_id");
            if (!call_id || call_id->empty()) {
                throw BadRequest("tool_result block requires 'tool_use_id'", "messages");
            }
            const auto content_it = block.find("content");
            std::string text =
                content_it == block.end() ? std::string{} : flatten_text_blocks(*content_it);
            if (const auto err_it = block.find("is_error");
                err_it != block.end() && err_it->is_boolean() && err_it->get<bool>()) {
                text = "[Tool Error]\n" + text;
            }
            out_messages.push_back(
                Json{{"role", "tool"}, {"tool_call_id", *call_id}, {"content", std::move(text)}});
            if (content_it != block.end() && content_it->is_array()) {
                for (const Json& sub : *content_it) {
                    if (!sub.is_object()) continue;
                    const std::string* sub_type = str_at(sub, "type");
                    if (sub_type && *sub_type == "image") {
                        user_parts.push_back(sub);
                    } else if (!sub_type || *sub_type != "text") {
                        throw BadRequest(
                            "unsupported tool_result content block type: " +
                                (sub_type ? *sub_type : std::string("<missing>")),
                            "messages");
                    }
                }
            }
        } else if (type && *type == "image") {
            user_parts.push_back(block);
        } else if (type && *type == "text") {
            if (const std::string* t = str_at(block, "text")) {
                user_parts.push_back(Json{{"type", "text"}, {"text", *t}});
            }
        } else {
            throw BadRequest(
                "unsupported content block type: " + (type ? *type : std::string("<missing>")),
                "messages");
        }
    }
    flush_user();
}

void convert_anthropic_assistant_blocks(const Json& blocks, Json& out_messages) {
    std::string text;
    std::string thinking;
    Json tool_calls = Json::array();
    for (const Json& block : blocks) {
        if (!block.is_object()) {
            if (block.is_string()) text += block.get<std::string>();
            continue;
        }
        const std::string* type = str_at(block, "type");
        if (type && *type == "text") {
            if (const std::string* t = str_at(block, "text")) text += *t;
        } else if (type && *type == "thinking") {
            if (const std::string* t = str_at(block, "thinking")) thinking += *t;
        } else if (type && *type == "tool_use") {
            const std::string* id = str_at(block, "id");
            const std::string* name = str_at(block, "name");
            if (!id || !name) throw BadRequest("tool_use block requires 'id' and 'name'", "messages");
            const auto input_it = block.find("input");
            const std::string args =
                input_it == block.end() || input_it->is_null() ? "{}" : input_it->dump();
            tool_calls.push_back(Json{{"id", *id},
                                      {"type", "function"},
                                      {"function", {{"name", *name}, {"arguments", args}}}});
        }
    }
    Json msg{{"role", "assistant"}, {"content", text}};
    if (!thinking.empty()) msg["reasoning_content"] = std::move(thinking);
    if (!tool_calls.empty()) msg["tool_calls"] = std::move(tool_calls);
    out_messages.push_back(std::move(msg));
}

Json convert_responses_content(const Json& content) {
    if (content.is_string()) return content;
    if (!content.is_array()) return flatten_text_blocks(content);
    Json parts = Json::array();
    for (const Json& p : content) {
        if (p.is_string()) {
            parts.push_back(Json{{"type", "text"}, {"text", p}});
            continue;
        }
        if (!p.is_object()) continue;
        const std::string* type = str_at(p, "type");
        if (type && (*type == "input_text" || *type == "output_text" || *type == "text")) {
            if (const std::string* t = str_at(p, "text")) {
                parts.push_back(Json{{"type", "text"}, {"text", *t}});
            }
        } else if (type && (*type == "input_image" || *type == "image_url" || *type == "image")) {
            parts.push_back(p);
        } else {
            throw BadRequest(
                "unsupported content part type: " + (type ? *type : std::string("<missing>")),
                "input");
        }
    }
    if (parts.size() == 1 && parts[0].contains("text")) return parts[0]["text"];
    return parts;
}

void flush_pending_assistant(Json& pending_calls, Json& out_messages) {
    if (pending_calls.empty()) return;
    if (!out_messages.empty() && out_messages.back().is_object() &&
        str_at(out_messages.back(), "role") != nullptr &&
        *str_at(out_messages.back(), "role") == "assistant") {
        Json& prev = out_messages.back();
        if (!prev.contains("tool_calls") || !prev["tool_calls"].is_array()) {
            prev["tool_calls"] = Json::array();
        }
        for (Json& tc : pending_calls) prev["tool_calls"].push_back(std::move(tc));
    } else {
        out_messages.push_back(
            Json{{"role", "assistant"}, {"content", ""}, {"tool_calls", std::move(pending_calls)}});
    }
    pending_calls = Json::array();
}

Json make_function_tool(const Json& src, const char* schema_key, const char* err_ctx) {
    const std::string* name = str_at(src, "name");
    if (!name) throw BadRequest("tool is missing 'name'", err_ctx);
    Json fn{{"name", *name}};
    if (const std::string* desc = str_at(src, "description")) fn["description"] = *desc;
    if (const auto schema = src.find(schema_key); schema != src.end() && !schema->is_null()) {
        fn["parameters"] = *schema;
    }
    return Json{{"type", "function"}, {"function", std::move(fn)}};
}

Json make_named_tool_choice(const std::string& name) {
    return Json{{"type", "function"}, {"function", {{"name", name}}}};
}

}  // namespace

Json anthropic_to_chat_body(const Json& body, bool require_max_tokens) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");

    Json out = Json::object();
    if (const auto it = body.find("max_tokens"); it != body.end() && !it->is_null()) {
        out["max_tokens"] = *it;
    } else if (require_max_tokens) {
        throw BadRequest("'max_tokens' is required", "max_tokens");
    } else {
        out["max_tokens"] = 1;
    }

    Json messages = Json::array();
    if (const auto sys = body.find("system"); sys != body.end() && !sys->is_null()) {
        const std::string sys_text = flatten_text_blocks(*sys);
        if (!sys_text.empty()) {
            messages.push_back(Json{{"role", "system"}, {"content", sys_text}});
        }
    }

    const auto msgs_it = body.find("messages");
    if (msgs_it == body.end() || !msgs_it->is_array() || msgs_it->empty()) {
        throw BadRequest("'messages' must be a non-empty array", "messages");
    }
    for (const Json& m : *msgs_it) {
        if (!m.is_object()) throw BadRequest("each message must be an object", "messages");
        const std::string* role = str_at(m, "role");
        if (!role) throw BadRequest("message is missing 'role'", "messages");
        const auto content_it = m.find("content");
        if (content_it == m.end() || content_it->is_null()) {
            messages.push_back(Json{{"role", *role}, {"content", ""}});
        } else if (content_it->is_string()) {
            messages.push_back(Json{{"role", *role}, {"content", *content_it}});
        } else if (content_it->is_array()) {
            if (*role == "assistant") {
                convert_anthropic_assistant_blocks(*content_it, messages);
            } else {
                convert_anthropic_user_blocks(*content_it, messages);
            }
        } else {
            throw BadRequest("message 'content' must be a string or array", "messages");
        }
    }
    out["messages"] = std::move(messages);

    if (const auto tools = body.find("tools"); tools != body.end() && !tools->is_null()) {
        if (!tools->is_array()) throw BadRequest("'tools' must be an array", "tools");
        Json mapped = Json::array();
        for (const Json& t : *tools) {
            if (!t.is_object()) continue;
            if (t.contains("function")) {
                mapped.push_back(t);
                continue;
            }
            mapped.push_back(make_function_tool(t, "input_schema", "tools"));
        }
        out["tools"] = std::move(mapped);
    }

    if (const auto tc = body.find("tool_choice"); tc != body.end() && !tc->is_null()) {
        if (tc->is_string()) {
            out["tool_choice"] = *tc;
        } else if (tc->is_object()) {
            const std::string* type = str_at(*tc, "type");
            if (type && *type == "auto") out["tool_choice"] = "auto";
            else if (type && *type == "any") out["tool_choice"] = "required";
            else if (type && *type == "none") out["tool_choice"] = "none";
            else if (type && *type == "tool") {
                if (const std::string* name = str_at(*tc, "name")) {
                    out["tool_choice"] = make_named_tool_choice(*name);
                }
            }
        }
    }

    if (const auto th = body.find("thinking"); th != body.end() && th->is_object()) {
        if (const std::string* type = str_at(*th, "type")) {
            if (*type == "disabled") out["enable_thinking"] = false;
            else if (*type == "enabled" || *type == "adaptive") out["enable_thinking"] = true;
        }
    }

    if (const auto stop = body.find("stop_sequences"); stop != body.end() && !stop->is_null()) {
        out["stop"] = *stop;
    }
    for (const char* k : {"temperature", "top_p", "top_k", "stream"}) {
        if (const auto it = body.find(k); it != body.end() && !it->is_null()) out[k] = *it;
    }
    return out;
}

Json responses_to_chat_body(const Json& body) {
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");

    if (const auto prev = body.find("previous_response_id");
        prev != body.end() && !prev->is_null()) {
        throw BadRequest("'previous_response_id' is not supported (server is stateless)",
                         "previous_response_id");
    }
    if (const auto bg = body.find("background");
        bg != body.end() && bg->is_boolean() && bg->get<bool>()) {
        throw BadRequest("'background' mode is not supported", "background");
    }

    Json out = Json::object();
    Json messages = Json::array();

    if (const auto instr = body.find("instructions"); instr != body.end() && !instr->is_null()) {
        if (!instr->is_string()) throw BadRequest("'instructions' must be a string", "instructions");
        const std::string& s = instr->get_ref<const std::string&>();
        if (!s.empty()) messages.push_back(Json{{"role", "system"}, {"content", s}});
    }

    const auto input_it = body.find("input");
    if (input_it == body.end() || input_it->is_null()) {
        throw BadRequest("'input' is required", "input");
    }
    if (input_it->is_string()) {
        messages.push_back(Json{{"role", "user"}, {"content", *input_it}});
    } else if (input_it->is_array()) {
        Json pending_calls = Json::array();
        Json pending_tool_images = Json::array();
        auto flush_tool_images = [&] {
            if (!pending_tool_images.empty()) {
                messages.push_back(
                    Json{{"role", "user"}, {"content", std::move(pending_tool_images)}});
                pending_tool_images = Json::array();
            }
        };
        for (const Json& item : *input_it) {
            if (item.is_string()) {
                flush_pending_assistant(pending_calls, messages);
                flush_tool_images();
                messages.push_back(Json{{"role", "user"}, {"content", item}});
                continue;
            }
            if (!item.is_object()) throw BadRequest("each input item must be an object", "input");
            const std::string* type = str_at(item, "type");
            const std::string* role = str_at(item, "role");

            if ((!type || *type == "message") && role) {
                flush_pending_assistant(pending_calls, messages);
                flush_tool_images();
                const std::string mapped_role = (*role == "developer") ? "system" : *role;
                const auto content_it = item.find("content");
                Json content = (content_it == item.end() || content_it->is_null())
                                   ? Json("")
                                   : convert_responses_content(*content_it);
                messages.push_back(Json{{"role", mapped_role}, {"content", std::move(content)}});
            } else if (type && *type == "function_call") {
                flush_tool_images();
                const std::string* call_id = str_at(item, "call_id");
                if (!call_id) call_id = str_at(item, "id");
                const std::string* name = str_at(item, "name");
                if (!call_id || !name) {
                    throw BadRequest("function_call item requires 'call_id' and 'name'", "input");
                }
                const auto args_it = item.find("arguments");
                const std::string args = args_it == item.end() || args_it->is_null()
                                             ? "{}"
                                             : (args_it->is_string() ? args_it->get<std::string>()
                                                                     : args_it->dump());
                pending_calls.push_back(Json{{"id", *call_id},
                                             {"type", "function"},
                                             {"function", {{"name", *name}, {"arguments", args}}}});
            } else if (type && *type == "function_call_output") {
                flush_pending_assistant(pending_calls, messages);
                const std::string* call_id = str_at(item, "call_id");
                if (!call_id) throw BadRequest("function_call_output requires 'call_id'", "input");
                const auto out_it = item.find("output");
                const std::string text = out_it == item.end() || out_it->is_null()
                                             ? std::string{}
                                             : flatten_text_blocks(*out_it);
                messages.push_back(
                    Json{{"role", "tool"}, {"tool_call_id", *call_id}, {"content", text}});
                if (out_it != item.end() && out_it->is_array()) {
                    for (const Json& sub : *out_it) {
                        if (!sub.is_object()) continue;
                        const std::string* sub_type = str_at(sub, "type");
                        if (sub_type && (*sub_type == "input_image" || *sub_type == "image_url" ||
                                         *sub_type == "image")) {
                            pending_tool_images.push_back(sub);
                        } else if (!sub_type || (*sub_type != "input_text" &&
                                                *sub_type != "output_text" && *sub_type != "text")) {
                            throw BadRequest(
                                "unsupported function_call_output part type: " +
                                    (sub_type ? *sub_type : std::string("<missing>")),
                                "input");
                        }
                    }
                }
            } else if (type && *type == "reasoning") {
                continue;
            }
        }
        flush_pending_assistant(pending_calls, messages);
        flush_tool_images();
    } else {
        throw BadRequest("'input' must be a string or an array", "input");
    }

    if (messages.empty()) throw BadRequest("'input' must produce at least one message", "input");
    out["messages"] = std::move(messages);

    if (const auto tools = body.find("tools"); tools != body.end() && !tools->is_null()) {
        if (!tools->is_array()) throw BadRequest("'tools' must be an array", "tools");
        Json mapped = Json::array();
        for (const Json& t : *tools) {
            if (!t.is_object()) continue;
            const std::string* type = str_at(t, "type");
            if (type && *type != "function") {
                // Codex CLI sends built-in `web_search` and `namespace` tool groups on every turn.
                if (*type == "namespace" || *type == "web_search" || *type == "web_search_preview") {
                    continue;
                }
                throw BadRequest("unsupported tool type: " + *type, "tools");
            }
            if (t.contains("function")) {
                mapped.push_back(t);
                continue;
            }
            mapped.push_back(make_function_tool(t, "parameters", "tools"));
        }
        if (!mapped.empty()) out["tools"] = std::move(mapped);
    }

    if (const auto tc = body.find("tool_choice"); tc != body.end() && !tc->is_null()) {
        if (tc->is_string()) {
            out["tool_choice"] = *tc;
        } else if (tc->is_object()) {
            const std::string* type = str_at(*tc, "type");
            if (type && *type == "function") {
                if (const std::string* name = str_at(*tc, "name")) {
                    out["tool_choice"] = make_named_tool_choice(*name);
                }
            }
        }
    }

    if (const auto r = body.find("reasoning"); r != body.end() && r->is_object()) {
        if (const std::string* effort = str_at(*r, "effort")) {
            out["reasoning_effort"] = *effort;
            if (*effort == "none") out["enable_thinking"] = false;
        }
    }

    if (const auto text = body.find("text"); text != body.end() && text->is_object()) {
        if (const auto fmt = text->find("format"); fmt != text->end() && fmt->is_object()) {
            const std::string* type = str_at(*fmt, "type");
            if (type && *type == "json_schema") {
                const auto schema_it = fmt->find("schema");
                if (schema_it == fmt->end() || !schema_it->is_object()) {
                    throw BadRequest(
                        "text.format requires an object 'schema' when type is 'json_schema'",
                        "text");
                }
                Json js{{"schema", *schema_it}};
                if (const std::string* name = str_at(*fmt, "name")) js["name"] = *name;
                if (fmt->contains("strict")) js["strict"] = (*fmt)["strict"];
                out["response_format"] = Json{{"type", "json_schema"}, {"json_schema", std::move(js)}};
            } else if (type) {
                out["response_format"] = Json{{"type", *type}};
            }
        }
    }

    if (const auto max_out = body.find("max_output_tokens");
        max_out != body.end() && !max_out->is_null()) {
        out["max_tokens"] = *max_out;
    }
    for (const char* k : {"temperature", "top_p", "stream"}) {
        if (const auto it = body.find(k); it != body.end() && !it->is_null()) out[k] = *it;
    }
    return out;
}

std::string anthropic_stop_reason(const std::optional<std::string>& finish_reason,
                                  bool has_stop_sequence) {
    if (has_stop_sequence) return "stop_sequence";
    if (!finish_reason.has_value()) return "end_turn";
    if (*finish_reason == "length") return "max_tokens";
    if (*finish_reason == "tool_calls") return "tool_use";
    return "end_turn";
}

Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens,
                            int output_tokens) {
    Json content = Json::array();
    if (!result.reasoning_content.empty()) {
        content.push_back(Json{
            {"type", "thinking"}, {"thinking", result.reasoning_content}, {"signature", ""}});
    }
    if (!result.content.empty() || (result.reasoning_content.empty() && result.tool_calls.empty())) {
        content.push_back(Json{{"type", "text"}, {"text", result.content}});
    }
    for (const text::ToolCall& tc : result.tool_calls) {
        Json parsed_input = Json::object();
        if (!tc.arguments.empty()) {
            try {
                parsed_input = Json::parse(tc.arguments);
                if (!parsed_input.is_object()) parsed_input = Json{{"raw", std::move(parsed_input)}};
            } catch (...) {
                parsed_input = Json{{"raw", tc.arguments}};
            }
        }
        content.push_back(Json{{"type", "tool_use"},
                               {"id", tc.id},
                               {"name", tc.name},
                               {"input", std::move(parsed_input)}});
    }

    return Json{{"id", std::string("msg_") + std::string(id)},
                {"type", "message"},
                {"role", "assistant"},
                {"model", model_id},
                {"content", std::move(content)},
                {"stop_reason",
                 anthropic_stop_reason(result.finish_reason, result.stop_sequence.has_value())},
                {"stop_sequence", result.stop_sequence ? Json(*result.stop_sequence) : Json(nullptr)},
                {"usage", {{"input_tokens", input_tokens}, {"output_tokens", output_tokens}}}};
}

Json anthropic_error_body(int status, std::string_view message) {
    const char* kind = status == 400 ? "invalid_request_error"
                       : status == 401 ? "authentication_error"
                       : status == 404 ? "not_found_error"
                       : status == 413 ? "request_too_large"
                       : status == 429 ? "rate_limit_error"
                       : status == 503 ? "overloaded_error"
                                       : "api_error";
    return Json{{"type", "error"}, {"error", {{"type", kind}, {"message", message}}}};
}

Json responses_object_json(std::string_view id, int64_t created, std::string_view model_id,
                           const text::Completion& result, int input_tokens,
                           int output_tokens, std::string_view status) {
    const std::string resolved_status =
        (status == "completed" && result.finish_reason.has_value() &&
         *result.finish_reason == "length")
            ? std::string("incomplete")
            : std::string(status);
    Json output = Json::array();
    if (resolved_status == "completed" || resolved_status == "incomplete") {
        if (!result.reasoning_content.empty()) {
            const std::size_t idx = output.size();
            output.push_back(Json{
                {"id", std::string("rs_") + std::string(id) + "_" + std::to_string(idx)},
                {"type", "reasoning"},
                {"status", resolved_status},
                {"summary", Json::array({Json{{"type", "summary_text"},
                                              {"text", result.reasoning_content}}})}});
        }
        if (!result.content.empty() ||
            (result.reasoning_content.empty() && result.tool_calls.empty())) {
            const std::size_t idx = output.size();
            output.push_back(Json{
                {"id", std::string("msg_") + std::string(id) + "_" + std::to_string(idx)},
                {"type", "message"},
                {"status", resolved_status},
                {"role", "assistant"},
                {"content", Json::array({Json{{"type", "output_text"},
                                              {"text", result.content},
                                              {"annotations", Json::array()}}})}});
        }
        for (const text::ToolCall& tc : result.tool_calls) {
            const std::size_t idx = output.size();
            output.push_back(Json{{"id", std::string("fc_") + std::string(id) + "_" + std::to_string(idx)},
                                  {"type", "function_call"},
                                  {"status", resolved_status},
                                  {"call_id", tc.id},
                                  {"name", tc.name},
                                  {"arguments", tc.arguments}});
        }
    }

    Json resp{{"id", std::string("resp_") + std::string(id)},
              {"object", "response"},
              {"created_at", created},
              {"status", resolved_status},
              {"model", model_id},
              {"output", std::move(output)}};
    if (resolved_status == "incomplete") {
        resp["incomplete_details"] = Json{{"reason", "max_output_tokens"}};
    }
    if (resolved_status == "completed" || resolved_status == "incomplete") {
        resp["usage"] = Json{{"input_tokens", input_tokens},
                             {"output_tokens", output_tokens},
                             {"total_tokens", input_tokens + output_tokens}};
    }
    return resp;
}

std::string sse_event_frame(std::string_view event, const Json& payload) {
    const std::string data = dump(payload);
    std::string out;
    out.reserve(event.size() + data.size() + 18);
    out.append("event: ").append(event).append("\ndata: ").append(data).append("\n\n");
    return out;
}

}  // namespace seppia::serve
