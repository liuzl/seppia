#pragma once

#include "serve/openai.h"
#include "text/chat.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace seppia::serve {

/// Convert an Anthropic `/v1/messages` (or `/v1/messages/count_tokens`) JSON body
/// into an OpenAI `/v1/chat/completions` JSON body accepted by `parse_request`.
Json anthropic_to_chat_body(const Json& body, bool require_max_tokens = true);

/// Convert an OpenAI `/v1/responses` JSON body into an OpenAI `/v1/chat/completions`
/// JSON body accepted by `parse_request`.
Json responses_to_chat_body(const Json& body);

/// Map an OpenAI finish_reason (`stop`, `length`, `tool_calls`) to Anthropic `stop_reason`.
std::string anthropic_stop_reason(const std::optional<std::string>& finish_reason,
                                  bool has_stop_sequence = false);

/// Build a non-streaming Anthropic `/v1/messages` JSON response.
Json anthropic_message_json(std::string_view id, std::string_view model_id,
                            const text::Completion& result, int input_tokens,
                            int output_tokens);

/// Build an Anthropic-formatted error JSON body (`{"type":"error","error":{...}}`).
Json anthropic_error_body(int status, std::string_view message);

/// Build a non-streaming or final OpenAI `/v1/responses` JSON object.
Json responses_object_json(std::string_view id, int64_t created, std::string_view model_id,
                           const text::Completion& result, int input_tokens,
                           int output_tokens, std::string_view status = "completed");

/// Format a named SSE event frame (`event: <name>\ndata: <json>\n\n`).
std::string sse_event_frame(std::string_view event, const Json& payload);

}  // namespace seppia::serve
