import argparse
import random
import json
import math
from typing import TYPE_CHECKING, Any, AsyncGenerator, Dict, List, Optional, Union
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatCompletionTokenLogprob,
    ChatMessage,
    ChoiceLogprobs,
    DeltaMessage,
    ErrorResponse,
    FunctionResponse,
    LogProbs,
    MessageProcessingResult,
    SglExt,
    ToolCall,
    ToolCallProcessingResult,
    ToolChoice,
    TopLogprob,
)
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.parser.jinja_template_utils import process_content_for_template_format
from sglang.srt.environ import envs
from sglang.srt.entrypoints.openai import encoding_dsv4, encoding_dsv32
from sglang.srt.utils.hf_transformers_utils import get_tokenizer

chat_encoding_spec_map = {
    "deepseekv32": "dsv32",
    "deepseekv4": "dsv4",
}


class OpenAIServingChat():

    def __init__(self, tokenizer_path: str, tool_call_parser: str):
        self.tool_call_parser = tool_call_parser
        self.chat_template_name = None

        # 'string' or 'openai' or None
        self.jinja_template_content_format = "string"
        # Values: "dsv32", "dsv4", or None.
        self.chat_encoding_spec = chat_encoding_spec_map.get(tool_call_parser, None)

        tokenizer_path = tokenizer_path
        tokenizer_mode = "auto"
        trust_remote_code = True
        revision = None
        tokenizer_backend = "huggingface"

        self.tokenizer = get_tokenizer(
            tokenizer_path,
            tokenizer_mode=tokenizer_mode,
            trust_remote_code=trust_remote_code,
            revision=revision,
            tokenizer_backend=tokenizer_backend,
        )

    def _handle_last_assistant_message(
        self,
        messages: List[Dict[str, Any]],
        request: ChatCompletionRequest,
    ) -> tuple[List[Dict[str, Any]], Optional[str]]:
        """
        Handle continue_final_message feature: separate final assistant message.

        If continue_final_message is enabled and the last message is from assistant,
        extract its content and remove it from the message list.
        If continue_final_message is False and the last message is from assistant,
        convert it to a user message to ensure the last message is always from user.

        Only processes text-based content (strings), ignoring multimodal content (lists).

        Args:
            messages: List of message dictionaries
            request: ChatCompletionRequest with continue_final_message flag

        Returns:
            Tuple of (processed_messages, assistant_prefix)
            - processed_messages: Messages with last assistant message handled appropriately
            - assistant_prefix: Content of the last assistant message (string only), or None
        """
        assistant_prefix = None
        if messages and messages[-1].get("role") == "assistant":
            last_content = messages[-1].get("content")
            # Only process string content, ignore multimodal content (lists)
            if isinstance(last_content, str):
                if request.continue_final_message:
                    # Extract content and remove the assistant message
                    assistant_prefix = last_content
                    messages = messages[:-1]
                else:
                    # Convert the last assistant message to user message
                    messages[-1] = {"role": "user", "content": last_content}
        return messages, assistant_prefix

    def _process_messages(
        self, request: ChatCompletionRequest, is_multimodal: bool
    ) -> MessageProcessingResult:
        """Process chat messages and apply chat template"""
        # GptOss model needs to keep special tokens for harmony parsing
        # if self.is_gpt_oss or self.is_gemma4:
        #     request.skip_special_tokens = False

        # self._patch_mistral_skip_special_tokens(request)

        # thinking_mode = self._get_reasoning_from_request(request)
        # # SGLang's ReasonerGrammarBackend owns the reasoning prefix
        # # when --reasoning-parser is configured, so builtin xgrammar
        # # tags must describe only the post-reasoning tool-call suffix.
        # xgrammar_reasoning = thinking_mode and (
        #     self.tokenizer_manager.server_args.reasoning_parser is not None
        # )
        thinking_mode = False
        xgrammar_reasoning = False
        tool_call_constraint = None

        # Apply chat template and its stop strings
        tools = None
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
            if not isinstance(request.tool_choice, str):
                tools = [
                    item.model_dump()
                    for item in request.tools
                    if item.function.name == request.tool_choice.function.name
                ]
            else:
                tools = [item.model_dump() for item in request.tools]
            if self.tool_call_parser:
                parser = FunctionCallParser(request.tools, self.tool_call_parser)
                tool_call_constraint = parser.get_structure_constraint(
                    request.tool_choice,
                    parallel_tool_calls=request.parallel_tool_calls,
                    thinking_mode=xgrammar_reasoning,
                )
            # Fallback: use generic JSON schema for required/named tool choice
            # only when no parser-specific constraint was set
            if tool_call_constraint is None and (
                request.tool_choice == "required"
                or isinstance(request.tool_choice, ToolChoice)
            ):
                json_schema = get_json_schema_constraint(
                    request.tools,
                    request.tool_choice,
                    parallel_tool_calls=request.parallel_tool_calls,
                )
                tool_call_constraint = ("json_schema", json_schema)

        # Use chat template
        if self.chat_template_name is None:
            result = self._apply_jinja_template(request, tools, is_multimodal)
        else:
            raise ValueError("invalid chat_template_name")

        result.tool_call_constraint = tool_call_constraint
        return result

    def _apply_jinja_template(
        self,
        request: ChatCompletionRequest,
        tools: Optional[List[Dict]],
        is_multimodal: bool,
    ) -> MessageProcessingResult:
        """Apply Jinja chat template"""
        prompt = ""
        prompt_ids = []
        openai_compatible_messages = []
        image_data = []
        video_data = []
        audio_data = []
        modalities = []

        template_content_format = self.jinja_template_content_format

        if self.chat_encoding_spec is not None:
            # Per-request wins; env is fallback default for benchmark
            # workflows that can't pass per-request chat_template_kwargs.
            thinking_requested = (request.chat_template_kwargs or {}).get(
                "thinking", envs.SGLANG_DEFAULT_THINKING.get()
            )
            thinking_mode = "thinking" if thinking_requested else "chat"
            messages = [msg.model_dump() for msg in request.messages]

            # dsv4/dsv32 are text-only and consume string content; flatten
            # OpenAI parts-list content here so the encoder sees a plain string.
            for i, msg in enumerate(messages):
                if isinstance(msg.get("content"), list):
                    messages[i] = process_content_for_template_format(
                        msg, "string", [], [], [], []
                    )

            for msg in messages:
                if msg.get("content") is None:
                    msg["content"] = ""
                processed_msg = process_content_for_template_format(
                    msg,
                    template_content_format,
                    image_data,
                    video_data,
                    audio_data,
                    modalities,
                    use_dpsk_v32_encoding=self.chat_encoding_spec == "dsv32",
                )
                msg.update(processed_msg)

            # Handle continue_final_message: separate final assistant message
            messages, assistant_prefix = self._handle_last_assistant_message(
                messages, request
            )

            if messages[0]["role"] != "system":
                # insert an empty system prompt to help render tool system prompt
                messages.insert(0, {"role": "system", "content": ""})
            if request.tools:
                messages[0]["tools"] = [tool.model_dump() for tool in request.tools]

            if self.chat_encoding_spec == "dsv4":
                # V4 encoder only accepts "max" / "high" / None.
                # OpenAI protocol defaults to "medium" which V4 rejects; drop it.
                # Fallback: if request didn't set it, try env SGLANG_DSV4_REASONING_EFFORT.
                effort_source = request.reasoning_effort
                if effort_source is None:
                    env_val = envs.SGLANG_DSV4_REASONING_EFFORT.get()
                    if env_val:
                        effort_source = env_val
                v4_reasoning_effort = (
                    effort_source if effort_source in ("max", "high") else None
                )
                if request.task is not None:
                    encoding_dsv4.attach_task_to_last_user_message(
                        messages, request.task
                    )
                real_input = encoding_dsv4.encode_messages(
                    messages,
                    thinking_mode=thinking_mode,
                    reasoning_effort=v4_reasoning_effort,
                )
            else:
                real_input = encoding_dsv32.encode_messages(
                    messages, thinking_mode=thinking_mode
                )
            prompt_ids = self.tokenizer.encode(real_input)

            # Append assistant prefix if continue_final_message is enabled
            if assistant_prefix:
                prompt_ids = self._append_assistant_prefix_to_prompt_ids(
                    prompt_ids, assistant_prefix
                )
        else:
            for message in request.messages:
                if message.content is None:
                    message.content = ""
                msg_dict = message.model_dump()

                # Process content based on detected template format
                processed_msg = process_content_for_template_format(
                    msg_dict,
                    template_content_format,
                    image_data,
                    video_data,
                    audio_data,
                    modalities,
                )

                processed_msg["content"] = normalize_tool_content(
                    processed_msg["role"], processed_msg.get("content")
                )

                # per the Transformers docs & maintainers, tool call arguments in
                # assistant-role messages with tool_calls need to be dicts not JSON str -
                # this is how tool-use chat templates will expect them moving forwards
                # so, for messages that have tool_calls, parse the string (which we get
                # from openAI format) to dict
                if (
                    processed_msg["role"] == "assistant"
                    and "tool_calls" in processed_msg
                    and isinstance(processed_msg["tool_calls"], list)
                ):
                    for item in processed_msg["tool_calls"]:
                        if "arguments" in item["function"] and isinstance(
                            item["function"]["arguments"], str
                        ):
                            item["function"]["arguments"] = orjson.loads(
                                item["function"]["arguments"]
                            )

                openai_compatible_messages.append(processed_msg)

            # Handle continue_final_message: separate final assistant message
            openai_compatible_messages, assistant_prefix = (
                self._handle_last_assistant_message(openai_compatible_messages, request)
            )

            extra_template_kwargs = {}
            if request.reasoning_effort is not None:
                extra_template_kwargs["reasoning_effort"] = request.reasoning_effort
            if request.chat_template_kwargs:
                extra_template_kwargs.update(request.chat_template_kwargs)

            try:
                prompt_ids = self.tokenizer.apply_chat_template(
                    openai_compatible_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    tools=tools,
                    return_dict=False,
                    **extra_template_kwargs,
                )
            except Exception as e:
                # If the first attempt fails, try with flat function-only format.
                # Some templates (e.g. Mistral) expect tools without the OpenAI wrapper.
                tools = (
                    [t["function"] if "function" in t else t for t in tools]
                    if tools
                    else None
                )
                try:
                    prompt_ids = self.tokenizer.apply_chat_template(
                        openai_compatible_messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        tools=tools,
                        return_dict=False,
                        **extra_template_kwargs,
                    )
                except jinja2.TemplateError as template_error:
                    # Template errors (e.g., from raise_exception in Jinja templates)
                    # should be treated as client errors (400 BadRequest)
                    raise ValueError(str(template_error)) from template_error

            # Append assistant prefix if continue_final_message is enabled
            if assistant_prefix:
                prompt_ids = self._append_assistant_prefix_to_prompt_ids(
                    prompt_ids, assistant_prefix
                )

                prompt = self.tokenizer.decode(prompt_ids)

        stop = request.stop
        image_data = image_data if image_data else None
        audio_data = audio_data if audio_data else None
        video_data = video_data if video_data else None
        modalities = modalities if modalities else []

        prompt = self.tokenizer.decode(prompt_ids)

        return MessageProcessingResult(
            prompt=prompt,
            prompt_ids=prompt_ids,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            modalities=modalities,
            stop=stop,
        )

def sample_output_tokens(
    mean: int,
    stdev: float | None,
    min_value: int | None,
    max_value: int | None,
    rng: random.Random,
) -> int:
    """
    Sample output token count from Gaussian distribution.

    If stdev is None or 0, returns the mean value directly.
    Applies min/max bounds after sampling. If min is not set but stdev is,
    defaults to 1. If max is not set but stdev is, defaults to mean + 5*stdev.

    :param mean: Average number of output tokens.
    :param stdev: Standard deviation for output tokens.
    :param min_value: Minimum allowed output tokens.
    :param max_value: Maximum allowed output tokens.
    :param rng: Random number generator instance.
    :return: Sampled integer token count.
    """
    if stdev is None or stdev <= 0:
        return mean

    sample = rng.gauss(mu=mean, sigma=stdev)
    effective_min = min_value if min_value is not None else 1
    effective_max = max_value if max_value is not None else mean + 5 * stdev

    return max(effective_min, min(math.ceil(sample), effective_max))

"""
example useage:
python convert_request.py \
--input-path  ../data.jsonl \
--tokenizer-path models/DeepSeek-V4-Flash-FP8/ \
--tool-call-parser deepseekv4  \
--output-tokens 1000  \
--max-request-num 100
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert OpenAI requests to GuideLLM dataset")
    parser.add_argument(
        "--input-path", type=str, required=True, help="Path to input JSONL file"
    )
    parser.add_argument(
        "--tokenizer-path", type=str, required=True, help="Path to tokenizer model"
    )
    parser.add_argument(
        "--tool-call-parser", type=str, required=True, help="Tool call parser name"
    )
    parser.add_argument(
        "--output-path", type=str, default=None, help="Path to output JSONL file"
    )
    parser.add_argument(
        "--max-request-num",
        type=int,
        default=100,
        help="max request num to process",
    )
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=1000,
        help="Average number of output tokens per request",
    )
    parser.add_argument(
        "--output-tokens-stdev",
        type=float,
        default=400,
        help="Standard deviation for output token Gaussian sampling",
    )
    parser.add_argument(
        "--output-tokens-min",
        type=int,
        default=None,
        help="Minimum output token count (default: 1 if stdev set)",
    )
    parser.add_argument(
        "--output-tokens-max",
        type=int,
        default=None,
        help="Maximum output token count (default: mean + 5*stdev if stdev set)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: 42)",
    )
    args = parser.parse_args()

    if args.output_path is None:
        args.output_path = args.input_path[:-6] + ".guidellm.jsonl"

    input_path = args.input_path
    tokenizer_path = args.tokenizer_path
    tool_call_parser = args.tool_call_parser

    if args.output_path is not None:
        output_path = args.output_path
    else:
        output_path = input_path[:-6] + ".guidellm.jsonl"

    openai_serving_chat = OpenAIServingChat(tokenizer_path, tool_call_parser)
    rng = random.Random(args.random_seed)

    out_lines = []
    line_cnt = 0
    with open(input_path, "r", encoding="utf-8") as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            if line_cnt >= args.max_request_num:
                    break
            line_cnt += 1
            print(f"process line: {line_cnt}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"Warning: skipping invalid JSON on line {line_cnt}: {exc}")
                continue

            payload = record["payload"]

            request = ChatCompletionRequest(**payload)

            # print("request:", request)

            processed_req = openai_serving_chat._process_messages(request, is_multimodal=False)
            # print("response:", response)
            prompt = processed_req.prompt
            print("prompt:", prompt)

            target_output = sample_output_tokens(
                mean=args.output_tokens,
                stdev=args.output_tokens_stdev,
                min_value=args.output_tokens_min,
                max_value=args.output_tokens_max,
                rng=rng,
            )

            output_record: dict[str, Any] = {
                "prompt": prompt,
                "output_tokens_count": target_output,
            }

            out_lines.append(json.dumps(output_record, ensure_ascii=False) + "\n")
        
    with open(output_path, "w", encoding="utf-8") as outfile:
        outfile.writelines(out_lines)
