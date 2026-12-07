#include "serve/chat.h"
#include "serve/adapters.h"

#include "core/host/log.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::serve {
namespace {

constexpr auto k_poll_interval = std::chrono::milliseconds(50);
constexpr auto k_heartbeat_interval = std::chrono::seconds(5);
constexpr std::string_view k_heartbeat_comment = ": keep-alive\n\n";

struct ClientDisconnected final : std::exception {
    const char* what() const noexcept override { return "client disconnected"; }
};

class SseTransport final {
  public:
    SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled)
        : sink_(sink), cancelled_(cancelled), last_write_(Clock::now()) {}

    void write(std::string_view payload) {
        if (cancelled_.load(std::memory_order_acquire) || !sink_.write(payload.data(), payload.size())) {
            cancelled_.store(true, std::memory_order_release);
            throw ClientDisconnected{};
        }
        last_write_ = Clock::now();
    }

    bool poll() {
        if (cancelled_.load(std::memory_order_acquire)) return true;
        if (sink_.is_writable && !sink_.is_writable()) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        const Clock::time_point now = Clock::now();
        if (now - last_write_ < k_heartbeat_interval) return false;
        if (!sink_.write(k_heartbeat_comment.data(), k_heartbeat_comment.size())) {
            cancelled_.store(true, std::memory_order_release);
            return true;
        }
        last_write_ = now;
        return false;
    }

  private:
    httplib::DataSink& sink_;
    std::atomic<bool>& cancelled_;
    Clock::time_point last_write_;
};

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
    send_json(res, status, error_body(status, message, param));
}

void send_protocol_error(httplib::Response& res, ApiProtocol protocol, int status,
                         std::string_view message,
                         const std::optional<std::string>& param = std::nullopt) {
    if (protocol == ApiProtocol::anthropic_messages) {
        send_json(res, status, anthropic_error_body(status, message));
    } else {
        send_error(res, status, message, param);
    }
}

std::string sse_frame(std::string_view payload) {
    std::string out;
    out.reserve(payload.size() + 8);
    out.append("data: ").append(payload).append("\n\n");
    return out;
}

double elapsed_s(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

struct Exchange {
    Exchange(std::shared_ptr<Job> job_in, text::StreamParser parser_in, bool stream_in,
             bool include_usage_in, ApiProtocol protocol_in)
        : job(std::move(job_in)),
          parser(std::move(parser_in)),
          stream(stream_in),
          include_usage(include_usage_in),
          protocol(protocol_in),
          created(static_cast<int64_t>(std::time(nullptr))) {}

    std::shared_ptr<Job> job;
    text::StreamParser parser;
    bool stream = false;
    bool include_usage = false;
    ApiProtocol protocol = ApiProtocol::chat_completions;
    int64_t created = 0;
    std::optional<std::string> failure;
    std::optional<Clock::time_point> first_token_at;
};

class AnthropicSseWriter final {
  public:
    AnthropicSseWriter(SseTransport& transport, std::string_view job_id, std::string_view model_id,
                       int input_tokens)
        : transport_(transport), job_id_(job_id), model_id_(model_id), input_tokens_(input_tokens) {
        transport_.write(sse_event_frame(
            "message_start",
            Json{{"type", "message_start"},
                 {"message",
                  {{"id", std::string("msg_") + job_id_},
                   {"type", "message"},
                   {"role", "assistant"},
                   {"content", Json::array()},
                   {"model", model_id_},
                   {"stop_reason", nullptr},
                   {"stop_sequence", nullptr},
                   {"usage", {{"input_tokens", input_tokens_}, {"output_tokens", 0}}}}}}));
    }

    void emit(const text::Delta& d) {
        if (!d.reasoning_content.empty()) {
            if (block_ != Block::thinking) {
                close_block();
                ++block_index_;
                block_ = Block::thinking;
                transport_.write(sse_event_frame(
                    "content_block_start",
                    Json{{"type", "content_block_start"},
                         {"index", block_index_},
                         {"content_block",
                          {{"type", "thinking"}, {"thinking", ""}, {"signature", ""}}}}));
            }
            transport_.write(sse_event_frame(
                "content_block_delta",
                Json{{"type", "content_block_delta"},
                     {"index", block_index_},
                     {"delta", {{"type", "thinking_delta"}, {"thinking", d.reasoning_content}}}}));
        }
        if (!d.content.empty()) {
            if (block_ != Block::text) {
                close_block();
                ++block_index_;
                block_ = Block::text;
                transport_.write(sse_event_frame(
                    "content_block_start",
                    Json{{"type", "content_block_start"},
                         {"index", block_index_},
                         {"content_block", {{"type", "text"}, {"text", ""}}}}));
            }
            transport_.write(sse_event_frame(
                "content_block_delta",
                Json{{"type", "content_block_delta"},
                     {"index", block_index_},
                     {"delta", {{"type", "text_delta"}, {"text", d.content}}}}));
        }
        if (d.tool_call.has_value()) {
            const text::ToolCallDelta& tc = *d.tool_call;
            if (block_ != Block::tool || tc.index != active_tool_index_) {
                close_block();
                ++block_index_;
                block_ = Block::tool;
                active_tool_index_ = tc.index;
                transport_.write(sse_event_frame(
                    "content_block_start",
                    Json{{"type", "content_block_start"},
                         {"index", block_index_},
                         {"content_block",
                          {{"type", "tool_use"},
                           {"id", tc.id.value_or("call_" + std::to_string(tc.index))},
                           {"name", tc.name.value_or("")},
                           {"input", Json::object()}}}}));
            }
            if (!tc.arguments.empty()) {
                transport_.write(sse_event_frame(
                    "content_block_delta",
                    Json{{"type", "content_block_delta"},
                         {"index", block_index_},
                         {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments}}}}));
            }
        }
    }

    void finish(const std::optional<std::string>& finish_reason,
                const std::optional<std::string>& stop_sequence, int output_tokens) {
        close_block();
        transport_.write(sse_event_frame(
            "message_delta",
            Json{{"type", "message_delta"},
                 {"delta",
                  {{"stop_reason",
                    anthropic_stop_reason(finish_reason, stop_sequence.has_value())},
                   {"stop_sequence", stop_sequence ? Json(*stop_sequence) : Json(nullptr)}}},
                 {"usage", {{"output_tokens", output_tokens}}}}));
        transport_.write(sse_event_frame("message_stop", Json{{"type", "message_stop"}}));
    }

  private:
    enum class Block { none, thinking, text, tool };

    void close_block() {
        if (block_ == Block::none) return;
        transport_.write(sse_event_frame(
            "content_block_stop", Json{{"type", "content_block_stop"}, {"index", block_index_}}));
        block_ = Block::none;
    }

    SseTransport& transport_;
    std::string job_id_;
    std::string model_id_;
    int input_tokens_ = 0;
    Block block_ = Block::none;
    int block_index_ = -1;
    int active_tool_index_ = -1;
};

class ResponsesSseWriter final {
  public:
    ResponsesSseWriter(SseTransport& transport, std::string_view job_id, int64_t created,
                       std::string_view model_id, int input_tokens)
        : transport_(transport),
          job_id_(job_id),
          created_(created),
          model_id_(model_id),
          input_tokens_(input_tokens) {
        const Json initial = responses_object_json(job_id_, created_, model_id_, {}, input_tokens_,
                                                   0, "in_progress");
        send_event("response.created", Json{{"type", "response.created"}, {"response", initial}});
        send_event("response.in_progress",
                   Json{{"type", "response.in_progress"}, {"response", initial}});
    }

    void emit(const text::Delta& d) {
        if (!d.reasoning_content.empty()) {
            if (item_ != Item::reasoning) {
                close_item();
                ++output_index_;
                item_ = Item::reasoning;
                item_reasoning_.clear();
                active_item_id_ = "rs_" + job_id_ + "_" + std::to_string(output_index_);
                send_event("response.output_item.added",
                           Json{{"type", "response.output_item.added"},
                                {"output_index", output_index_},
                                {"item",
                                 {{"id", active_item_id_},
                                  {"type", "reasoning"},
                                  {"status", "in_progress"},
                                  {"summary", Json::array()}}}});
                send_event("response.reasoning_summary_part.added",
                           Json{{"type", "response.reasoning_summary_part.added"},
                                {"item_id", active_item_id_},
                                {"output_index", output_index_},
                                {"summary_index", 0},
                                {"part", {{"type", "summary_text"}, {"text", ""}}}});
            }
            item_reasoning_ += d.reasoning_content;
            send_event("response.reasoning_summary_text.delta",
                       Json{{"type", "response.reasoning_summary_text.delta"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"summary_index", 0},
                            {"delta", d.reasoning_content}});
        }
        if (!d.content.empty()) {
            if (item_ != Item::message) {
                close_item();
                ++output_index_;
                item_ = Item::message;
                item_text_.clear();
                active_item_id_ = "msg_" + job_id_ + "_" + std::to_string(output_index_);
                send_event("response.output_item.added",
                           Json{{"type", "response.output_item.added"},
                                {"output_index", output_index_},
                                {"item",
                                 {{"id", active_item_id_},
                                  {"type", "message"},
                                  {"status", "in_progress"},
                                  {"role", "assistant"},
                                  {"content", Json::array()}}}});
                send_event("response.content_part.added",
                           Json{{"type", "response.content_part.added"},
                                {"item_id", active_item_id_},
                                {"output_index", output_index_},
                                {"content_index", 0},
                                {"part",
                                 {{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}}}});
            }
            item_text_ += d.content;
            send_event("response.output_text.delta",
                       Json{{"type", "response.output_text.delta"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"delta", d.content}});
        }
        if (d.tool_call.has_value()) {
            const text::ToolCallDelta& tc = *d.tool_call;
            if (item_ != Item::function_call || tc.index != active_tool_index_) {
                close_item();
                ++output_index_;
                item_ = Item::function_call;
                active_tool_index_ = tc.index;
                item_tool_ = text::ToolCall{
                    tc.id.value_or("call_" + std::to_string(tc.index)), tc.name.value_or(""), ""};
                active_item_id_ = "fc_" + job_id_ + "_" + std::to_string(output_index_);
                send_event("response.output_item.added",
                           Json{{"type", "response.output_item.added"},
                                {"output_index", output_index_},
                                {"item",
                                 {{"id", active_item_id_},
                                  {"type", "function_call"},
                                  {"status", "in_progress"},
                                  {"call_id", item_tool_.id},
                                  {"name", item_tool_.name},
                                  {"arguments", ""}}}});
            }
            if (!tc.arguments.empty()) {
                item_tool_.arguments += tc.arguments;
                send_event("response.function_call_arguments.delta",
                           Json{{"type", "response.function_call_arguments.delta"},
                                {"item_id", active_item_id_},
                                {"output_index", output_index_},
                                {"delta", tc.arguments}});
            }
        }
    }

    void finish(const std::optional<std::string>& finish_reason, int output_tokens) {
        const bool is_incomplete = finish_reason.has_value() && *finish_reason == "length";
        if (item_ == Item::none && completed_output_.empty()) {
            ++output_index_;
            item_ = Item::message;
            item_text_.clear();
            active_item_id_ = "msg_" + job_id_ + "_" + std::to_string(output_index_);
            send_event("response.output_item.added",
                       Json{{"type", "response.output_item.added"},
                            {"output_index", output_index_},
                            {"item",
                             {{"id", active_item_id_},
                              {"type", "message"},
                              {"status", "in_progress"},
                              {"role", "assistant"},
                              {"content", Json::array()}}}});
            send_event("response.content_part.added",
                       Json{{"type", "response.content_part.added"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"part",
                             {{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}}}});
        }
        close_item(is_incomplete ? "incomplete" : "completed");
        const std::string status = is_incomplete ? "incomplete" : "completed";
        Json terminal{{"id", "resp_" + job_id_},
                      {"object", "response"},
                      {"created_at", created_},
                      {"status", status},
                      {"model", model_id_},
                      {"output", completed_output_},
                      {"usage",
                       {{"input_tokens", input_tokens_},
                        {"output_tokens", output_tokens},
                        {"total_tokens", input_tokens_ + output_tokens}}}};
        if (is_incomplete) {
            terminal["incomplete_details"] = Json{{"reason", "max_output_tokens"}};
        }
        const char* event_name = is_incomplete ? "response.incomplete" : "response.completed";
        send_event(event_name, Json{{"type", event_name}, {"response", std::move(terminal)}});
    }

    void fail(std::string_view message, int output_tokens) {
        close_item("incomplete");
        Json failed = responses_object_json(job_id_, created_, model_id_, {}, input_tokens_,
                                            output_tokens, "failed");
        failed["output"] = completed_output_;
        failed["error"] = Json{{"code", "server_error"}, {"message", message}};
        send_event("response.failed",
                   Json{{"type", "response.failed"}, {"response", std::move(failed)}});
    }

  private:
    enum class Item { none, reasoning, message, function_call };

    void send_event(std::string_view event, Json payload) {
        payload["sequence_number"] = seq_++;
        transport_.write(sse_event_frame(event, payload));
    }

    void close_item(std::string_view item_status = "completed") {
        if (item_ == Item::none) return;
        if (item_ == Item::reasoning) {
            send_event("response.reasoning_summary_text.done",
                       Json{{"type", "response.reasoning_summary_text.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"summary_index", 0},
                            {"text", item_reasoning_}});
            send_event("response.reasoning_summary_part.done",
                       Json{{"type", "response.reasoning_summary_part.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"summary_index", 0},
                            {"part", {{"type", "summary_text"}, {"text", item_reasoning_}}}});
            Json done_item{{"id", active_item_id_},
                           {"type", "reasoning"},
                           {"status", item_status},
                           {"summary", Json::array({Json{{"type", "summary_text"},
                                                         {"text", item_reasoning_}}})}};
            send_event("response.output_item.done",
                       Json{{"type", "response.output_item.done"},
                            {"output_index", output_index_},
                            {"item", done_item}});
            completed_output_.push_back(std::move(done_item));
        } else if (item_ == Item::message) {
            send_event("response.output_text.done",
                       Json{{"type", "response.output_text.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"text", item_text_}});
            send_event("response.content_part.done",
                       Json{{"type", "response.content_part.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"content_index", 0},
                            {"part",
                             {{"type", "output_text"},
                              {"text", item_text_},
                              {"annotations", Json::array()}}}});
            Json done_item{{"id", active_item_id_},
                           {"type", "message"},
                           {"status", item_status},
                           {"role", "assistant"},
                           {"content",
                            Json::array({Json{{"type", "output_text"},
                                              {"text", item_text_},
                                              {"annotations", Json::array()}}})}};
            send_event("response.output_item.done",
                       Json{{"type", "response.output_item.done"},
                            {"output_index", output_index_},
                            {"item", done_item}});
            completed_output_.push_back(std::move(done_item));
        } else if (item_ == Item::function_call) {
            send_event("response.function_call_arguments.done",
                       Json{{"type", "response.function_call_arguments.done"},
                            {"item_id", active_item_id_},
                            {"output_index", output_index_},
                            {"arguments", item_tool_.arguments}});
            Json done_item{{"id", active_item_id_},
                           {"type", "function_call"},
                           {"status", item_status},
                           {"call_id", item_tool_.id},
                           {"name", item_tool_.name},
                           {"arguments", item_tool_.arguments}};
            send_event("response.output_item.done",
                       Json{{"type", "response.output_item.done"},
                            {"output_index", output_index_},
                            {"item", done_item}});
            completed_output_.push_back(std::move(done_item));
        }
        item_ = Item::none;
    }

    SseTransport& transport_;
    std::string job_id_;
    int64_t created_ = 0;
    std::string model_id_;
    int input_tokens_ = 0;
    Item item_ = Item::none;
    std::string active_item_id_;
    std::string item_reasoning_;
    std::string item_text_;
    text::ToolCall item_tool_;
    Json completed_output_ = Json::array();
    int output_index_ = -1;
    int active_tool_index_ = -1;
    int seq_ = 0;
};

struct StreamState {
    explicit StreamState(std::shared_ptr<Exchange> x_in) : x(std::move(x_in)) {}

    std::shared_ptr<Exchange> x;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

void pump(Exchange& x, const std::function<bool()>& is_gone,
          const std::function<void(std::vector<text::Delta>&)>& emit) {
    Clock::time_point last_check = Clock::now();
    std::vector<text::Delta> deltas;
    for (;;) {
        JobBatch batch = x.job->take(k_poll_interval);
        const Clock::time_point now = Clock::now();
        if (now - last_check >= k_poll_interval) {
            last_check = now;
            if (is_gone()) throw ClientDisconnected{};
        }
        if (batch.empty()) continue;

        deltas.clear();
        for (const int32_t tok : batch.tokens) {
            if (x.parser.finished()) continue;
            if (!x.first_token_at.has_value()) x.first_token_at = Clock::now();
            x.parser.feed(tok, deltas);
            if (x.parser.finished()) x.job->cancel();
        }
        if (batch.failure.has_value()) x.failure = std::move(batch.failure);
        if (x.parser.finished() || batch.end) x.parser.finish(deltas);
        if (!deltas.empty()) emit(deltas);
        if (x.parser.finish_reason().has_value()) break;
    }
}

void log_completion(const Exchange& x) {
    const Clock::time_point now = Clock::now();
    const Job& job = *x.job;
    const double queued_s = elapsed_s(job.started_at().value_or(now) - job.submitted_at);
    const int n = x.parser.num_tokens();
    const double ttft_s = x.first_token_at.has_value() ? elapsed_s(*x.first_token_at - job.submitted_at) : 0.0;
    const double tok_s =
        (x.first_token_at.has_value() && n > 1)
            ? static_cast<double>(n - 1) / std::max(elapsed_s(now - *x.first_token_at), 1e-9)
            : 0.0;
    const std::string finish = x.parser.finish_reason().value_or("none");

    char fields[320];
    std::snprintf(fields, sizeof(fields),
                  "id=%s prompt=%zu completion=%d finish=%s queued_s=%.3f ttft_s=%.3f tok_s=%.1f",
                  job.id.c_str(), job.prompt_ids.size(), n, finish.c_str(), queued_s, ttft_s, tok_s);
    log::emit("chat", fields);
}

void log_disconnect(const Exchange& x) {
    char fields[192];
    std::snprintf(fields, sizeof(fields), "id=%s tokens=%d reason=client_disconnected",
                  x.job->id.c_str(), x.parser.num_tokens());
    log::emit("cancel", fields);
}

}  // namespace

void send_json(httplib::Response& res, int status, const Json& body) {
    res.status = status;
    res.set_content(dump(body), "application/json");
}

ChatService::ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options)
    : engine_(engine),
      fmt_(fmt),
      model_id_(options.model_id.empty() ? std::string(engine.model_id()) : std::move(options.model_id)),
      max_model_len_(options.max_model_len > 0
                         ? std::min(options.max_model_len, engine.max_ctx_tokens())
                         : engine.max_ctx_tokens()),
      sampling_defaults_(options.sampling),
      image_options_([&] {
          ImageOptions img = options.images;
          img.enabled = img.enabled && engine.has_vision();
          return img;
      }()),
      structured_outputs_(options.structured_outputs),
      created_(static_cast<int64_t>(std::time(nullptr))),
      grammar_(fmt),
      scheduler_(engine, fmt.stop_ids(), options.max_queue) {}

ChatService::~ChatService() { close(); }

void ChatService::close() { scheduler_.close(); }

Json ChatService::model_card() const {
    return Json{
        {"id", model_id_},
        {"object", "model"},
        {"created", created_},
        {"owned_by", "seppia"},
        {"max_model_len", max_model_len_},
        {"input_modalities", image_options_.enabled ? Json::array({"text", "image"}) : Json::array({"text"})},
    };
}

Json ChatService::health_json() const {
    const SchedulerStats st = scheduler_.stats();
    return Json{
        {"status", "ok"},
        {"model", model_id_},
        {"waiting", st.waiting},
        {"running", st.running},
        {"max_queue", st.max_queue},
    };
}

Json ChatService::live_stats_json() const {
    LiveStats live = engine_.live_stats();
    if (!model_id_.empty()) live.model_id = model_id_;
    if (live.max_ctx_tokens <= 0) live.max_ctx_tokens = max_model_len_;
    return stats_json(live, scheduler_.stats());
}

void ChatService::handle_completions(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::chat_completions);
}

void ChatService::handle_messages(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::anthropic_messages);
}

void ChatService::handle_responses(const httplib::Request& req, httplib::Response& res) {
    handle_protocol(req, res, ApiProtocol::openai_responses);
}

void ChatService::handle_count_tokens(const httplib::Request& req, httplib::Response& res) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_protocol_error(res, ApiProtocol::anthropic_messages, 411, "Content-Length required");
        return;
    }
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_protocol_error(res, ApiProtocol::anthropic_messages, 400,
                                std::string("invalid JSON body: ") + e.what());
            return;
        }
        const Json chat_body = anthropic_to_chat_body(body, /*require_max_tokens=*/false);
        const ChatRequest parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_,
                                                 image_options_, structured_outputs_,
                                                 /*check_room=*/false);
        send_json(res, 200, Json{{"input_tokens", static_cast<int>(parsed.prompt_ids.size())}});
    } catch (const BadRequest& e) {
        send_protocol_error(res, ApiProtocol::anthropic_messages, e.status, e.what(), e.param);
    } catch (const text::ChatError& e) {
        send_protocol_error(res, ApiProtocol::anthropic_messages, 400, e.what(), e.param);
    } catch (const std::exception& e) {
        log::error(std::string("count_tokens error: ") + e.what());
        send_protocol_error(res, ApiProtocol::anthropic_messages, 500,
                            std::string("internal error: ") + e.what());
    }
}

void ChatService::handle_protocol(const httplib::Request& req, httplib::Response& res,
                                  ApiProtocol protocol) {
    if (!req.has_header("Content-Length") && !req.has_header("Transfer-Encoding")) {
        res.set_header("Connection", "close");
        send_protocol_error(res, protocol, 411, "Content-Length required");
        return;
    }

    ChatRequest parsed;
    try {
        Json body;
        try {
            body = Json::parse(req.body);
        } catch (const Json::parse_error& e) {
            send_protocol_error(res, protocol, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) throw BadRequest("request body must be a JSON object");
        const bool needs_translation = protocol == ApiProtocol::anthropic_messages ||
                                       protocol == ApiProtocol::openai_responses;
        const Json translated =
            protocol == ApiProtocol::anthropic_messages ? anthropic_to_chat_body(body)
            : protocol == ApiProtocol::openai_responses ? responses_to_chat_body(body)
                                                        : Json();
        const Json& chat_body = needs_translation ? translated : body;
        parsed = parse_request(chat_body, fmt_, max_model_len_, sampling_defaults_, image_options_,
                               structured_outputs_);
        if (parsed.response_format.is_constrained()) {
            parsed.sampling.constraint =
                grammar_.create_constraint(parsed.response_format, parsed.prefill_ids);
        }
    } catch (const BadRequest& e) {
        send_protocol_error(res, protocol, e.status, e.what(), e.param);
        return;
    } catch (const text::ChatError& e) {
        send_protocol_error(res, protocol, 400, e.what(), e.param);
        return;
    } catch (const text::GrammarError& e) {
        send_protocol_error(res, protocol, 400, e.what(), "response_format");
        return;
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(res, protocol, 500, std::string("internal error: ") + e.what());
        return;
    }

    try {
        complete(req, res, std::move(parsed), protocol);
    } catch (const std::exception& e) {
        log::error(std::string("completions error: ") + e.what());
        send_protocol_error(res, protocol, 500, std::string("internal error: ") + e.what());
    }
}

void ChatService::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request,
                           ApiProtocol protocol) {
    auto job = std::make_shared<Job>(std::move(request.prompt_ids), request.max_new_tokens,
                                     request.sampling, std::move(request.images));
    if (!scheduler_.submit(job)) {
        res.set_header("Retry-After", "1");
        send_protocol_error(res, protocol, 503, "server busy: request queue is full");
        return;
    }

    text::StreamOptions stream_opts;
    stream_opts.stop = std::move(request.stop);
    stream_opts.accumulate = !request.stream;
    stream_opts.tools = std::move(request.tools);
    text::StreamParser parser = fmt_.parser(request.prefill_ids, std::move(stream_opts));
    auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), request.stream,
                                        request.include_usage, protocol);

    if (!x->stream) {
        try {
            pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
        } catch (const ClientDisconnected&) {
            scheduler_.withdraw(x->job);
            log_disconnect(*x);
            res.set_header("Connection", "close");
            send_error(res, 500, "client disconnected");
            return;
        }
        log_completion(*x);
        if (x->failure.has_value()) {
            send_protocol_error(res, x->protocol, 500, *x->failure);
            return;
        }
        const text::Completion result = x->parser.result();
        const int input_tokens = static_cast<int>(x->job->prompt_ids.size());
        const int output_tokens = x->parser.num_tokens();
        if (x->protocol == ApiProtocol::anthropic_messages) {
            send_json(res, 200,
                      anthropic_message_json(x->job->id, model_id_, result, input_tokens,
                                             output_tokens));
        } else if (x->protocol == ApiProtocol::openai_responses) {
            send_json(res, 200,
                      responses_object_json(x->job->id, x->created, model_id_, result,
                                            input_tokens, output_tokens));
        } else {
            send_json(res, 200,
                      completion_json(x->job->id, x->created, model_id_, result, input_tokens,
                                      output_tokens));
        }
        return;
    }

    auto state = std::make_shared<StreamState>(std::move(x));
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, state](std::size_t, httplib::DataSink& sink) -> bool {
            try {
                if (state->started.exchange(true, std::memory_order_acq_rel)) {
                    sink.done();
                    return true;
                }
                Exchange& ex = *state->x;
                SseTransport transport(sink, state->cancelled);
                const int input_tokens = static_cast<int>(ex.job->prompt_ids.size());
                std::unique_ptr<AnthropicSseWriter> anth_writer;
                std::unique_ptr<ResponsesSseWriter> resp_writer;
                try {
                    if (ex.protocol == ApiProtocol::anthropic_messages) {
                        anth_writer = std::make_unique<AnthropicSseWriter>(
                            transport, ex.job->id, model_id_, input_tokens);
                    } else if (ex.protocol == ApiProtocol::openai_responses) {
                        resp_writer = std::make_unique<ResponsesSseWriter>(
                            transport, ex.job->id, ex.created, model_id_, input_tokens);
                    } else {
                        transport.write(sse_frame(dump(chunk_json(
                            ex.job->id, ex.created, model_id_,
                            Json{{"role", "assistant"}, {"content", ""}}, std::nullopt,
                            ex.include_usage))));
                    }
                    pump(ex, [&] { return transport.poll(); },
                         [&](std::vector<text::Delta>& deltas) {
                             for (const text::Delta& d : text::merge_deltas(deltas)) {
                                 if (anth_writer) {
                                     anth_writer->emit(d);
                                 } else if (resp_writer) {
                                     resp_writer->emit(d);
                                 } else {
                                     transport.write(sse_frame(dump(chunk_json(
                                         ex.job->id, ex.created, model_id_, delta_json(d),
                                         std::nullopt, ex.include_usage,
                                         ex.parser.num_tokens()))));
                                 }
                             }
                         });
                } catch (const ClientDisconnected&) {
                    scheduler_.withdraw(ex.job);
                    log_disconnect(ex);
                    return false;
                }
                log_completion(ex);
                try {
                    if (ex.failure.has_value()) {
                        if (anth_writer) {
                            transport.write(sse_event_frame(
                                "error", anthropic_error_body(500, *ex.failure)));
                        } else if (resp_writer) {
                            resp_writer->fail(*ex.failure, ex.parser.num_tokens());
                        } else {
                            transport.write(sse_frame(dump(error_body(500, *ex.failure))));
                            transport.write(sse_frame("[DONE]"));
                        }
                    } else if (anth_writer) {
                        anth_writer->finish(ex.parser.finish_reason(), ex.parser.stop_sequence(),
                                            ex.parser.num_tokens());
                    } else if (resp_writer) {
                        resp_writer->finish(ex.parser.finish_reason(), ex.parser.num_tokens());
                    } else {
                        transport.write(sse_frame(dump(chunk_json(
                            ex.job->id, ex.created, model_id_, Json::object(),
                            ex.parser.finish_reason(), ex.include_usage,
                            ex.parser.num_tokens()))));
                        if (ex.include_usage) {
                            transport.write(sse_frame(dump(usage_chunk_json(
                                ex.job->id, ex.created, model_id_, input_tokens,
                                ex.parser.num_tokens()))));
                        }
                        transport.write(sse_frame("[DONE]"));
                    }
                } catch (const ClientDisconnected&) {
                    return false;
                }
                sink.done();
                return true;
            } catch (const std::exception& e) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error(std::string("sse stream error: ") + e.what());
                return false;
            } catch (...) {
                state->cancelled.store(true, std::memory_order_release);
                scheduler_.withdraw(state->x->job);
                log::error("sse stream error: unknown exception");
                return false;
            }
        },
        [this, state](bool success) {
            if (!success || !state->started.load(std::memory_order_acquire)) {
                scheduler_.withdraw(state->x->job);
            }
        });
}

}  // namespace seppia::serve
