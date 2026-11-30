from typing import List
import torch.cuda
import outlines.generate as generate
import outlines.models as models
from tqdm import tqdm

from .base import LLMConfig
from ..utils.llm_utils import TextChatMessage, get_pydantic_model
from ..utils.logging_utils import get_logger

logger = get_logger(__name__)

from transformers import PreTrainedTokenizer, AutoModelForCausalLM, AutoTokenizer

def convert_text_chat_messages_to_strings(messages: List[TextChatMessage], tokenizer: PreTrainedTokenizer, add_assistant_header=True) -> List[str]:
    return tokenizer.apply_chat_template(conversation=messages, tokenize=False)

def convert_text_chat_messages_to_input_string(messages: List[TextChatMessage], tokenizer: PreTrainedTokenizer, add_assistant_header=True) -> str:
    prompt = tokenizer.apply_chat_template(
        conversation=messages,
        chat_template=None,
        tokenize=False,
        add_generation_prompt=True,
        continue_final_message=False,
        tools=None,
        documents=None,
    )
    return prompt

class TransformersOffline:

    def _init_llm_config(self) -> None:
        self.llm_config = LLMConfig()

    def __init__(self, global_config, cache_dir=None, cache_filename=None, max_model_len=4096, **kwargs):
        model_name = kwargs.get('model_name', global_config.llm_name)
        if model_name is None:
            model_name = 'meta-llama/Llama-3.1-8B-Instruct'
        model_name = model_name.removeprefix("Transformers/")
        import os
        self.model_name = model_name
        self.tokenizer = kwargs.get("tokenizer") or AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = kwargs.get("model") or AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map='auto',
            torch_dtype=torch.bfloat16,
        )
        self.batch_size = 4
        
        if cache_filename is None:
            cache_filename = f'{model_name.replace("/", "_")}_cache.sqlite'
        if cache_dir is None:
            cache_dir = os.path.join(global_config.save_dir, "llm_cache")
        self.cache_file_name = os.path.join(cache_dir, cache_filename)
    
    def _generate_text(self, prompt_text: str, max_tokens: int) -> str:
        model_inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        generated = self.model.generate(
            **model_inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        completion_ids = generated[:, model_inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(completion_ids[0], skip_special_tokens=True)

    def infer(self, messages: List[TextChatMessage], max_tokens=2048):
        logger.info(f"Calling Transformers offline, # of messages {len(messages)}")
        prompt_text = convert_text_chat_messages_to_input_string(messages, self.tokenizer)
        response = self._generate_text(prompt_text, max_tokens)
        prompt_tokens = len(self.tokenizer.encode(prompt_text))
        completion_tokens = len(self.tokenizer.encode(response))
        metadata = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }
        return response, metadata

    @staticmethod
    def _empty_structured_completion(guided_json, json_template):
        """Return a valid, explicitly empty completion for a failed OpenIE item.

        OpenIE is an indexing convenience rather than a reason to abandon a
        long-running corpus build.  The supported schemas all have one list
        field, so an empty list faithfully means that no structured facts were
        accepted for this particular document.
        """
        fields = {
            "ner": "named_entities",
            "triples": "triples",
            "fact": "fact",
        }
        field = fields.get(json_template)
        if field is None:
            raise RuntimeError(f"Cannot create an empty completion for schema {json_template!r}")
        return guided_json(**{field: []})

    def _generate_json_batch_with_retry(self, generator, prompts, max_tokens, start, end, empty_completion):
        """Retry batch output, then isolate malformed prompts instead of aborting.

        Outlines validates a whole batch together.  One unusually verbose
        generation can therefore make every otherwise valid item in that
        batch fail.  After the normal larger-budget retry, retry each item on
        its own.  A single item that remains unparsable becomes an auditable
        empty OpenIE result; other corpus documents continue to be indexed.
        """
        try:
            return generator(prompts, max_tokens=max_tokens)
        except Exception as initial_error:
            retry_tokens = min(max_tokens * 2, 8192)
            logger.warning(
                "Structured generation failed for prompts %d:%d at max_tokens=%d; "
                "retrying with max_tokens=%d.",
                start,
                end,
                max_tokens,
                retry_tokens,
            )
            try:
                return generator(prompts, max_tokens=retry_tokens)
            except Exception as retry_error:
                if len(prompts) == 1:
                    logger.error(
                        "Structured generation permanently failed for prompt %d "
                        "after %d/%d tokens (%s; %s); recording an empty result.",
                        start,
                        max_tokens,
                        retry_tokens,
                        type(initial_error).__name__,
                        type(retry_error).__name__,
                    )
                    return [empty_completion()]
                logger.warning(
                    "Structured generation still failed for prompts %d:%d after retry; "
                    "isolating %d prompts (%s).",
                    start,
                    end,
                    len(prompts),
                    type(retry_error).__name__,
                )
                isolated = []
                for offset, prompt in enumerate(prompts):
                    result = self._generate_json_batch_with_retry(
                        generator,
                        [prompt],
                        max_tokens,
                        start + offset,
                        start + offset + 1,
                        empty_completion,
                    )
                    if isinstance(result, list):
                        isolated.extend(result)
                    else:
                        isolated.append(result)
                return isolated

    def batch_infer(self, messages_list: List[List[TextChatMessage]], max_tokens=2048, json_template=None):
        if len(messages_list) > 1:
            logger.info(f"Calling Transformers offline, # of messages {len(messages_list)}, using batchsize = 4")

        all_prompt_texts = [convert_text_chat_messages_to_input_string(messages, self.tokenizer) for messages in messages_list]

        guided = None
        if json_template is not None:
            guided_json = get_pydantic_model(json_template)
            outlines_model = models.Transformers(self.model, self.tokenizer)
            generator = generate.json(outlines_model, guided_json)
            transformers_outputs = []
            batch_starts = range(0, len(all_prompt_texts), self.batch_size)
            for i in tqdm(
                batch_starts,
                total=(len(all_prompt_texts) + self.batch_size - 1) // self.batch_size,
                desc=f"{json_template} generation",
                unit="batch",
            ):
                batch = all_prompt_texts[i:i + self.batch_size]
                transformers_output = self._generate_json_batch_with_retry(
                    generator,
                    batch,
                    max_tokens,
                    i,
                    i + len(batch),
                    lambda: self._empty_structured_completion(guided_json, json_template),
                )
                if not isinstance(transformers_output, list):
                    transformers_output = [transformers_output]
                transformers_outputs.extend(transformers_output)
            all_responses = [completion.model_dump_json() for completion in transformers_outputs]
        else:
            all_responses = [self._generate_text(prompt_text, max_tokens) for prompt_text in all_prompt_texts]
        if len(all_responses) != len(messages_list):
            raise RuntimeError(f"Transformers offline returned {len(all_responses)} outputs for {len(messages_list)} prompts.")
        all_prompt_tokens = [len(self.tokenizer.encode(prompt)) for prompt in all_prompt_texts]
        all_completion_tokens = [len(self.tokenizer.encode(response)) for response in all_responses]

        metadata = {
            "prompt_tokens": sum(all_prompt_tokens),
            "completion_tokens": sum(all_completion_tokens),
            "num_request": len(messages_list)
        }
        return all_responses, metadata
