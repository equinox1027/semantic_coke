"""Lightweight generation without hidden states or embeddings."""

from __future__ import annotations

import logging

import torch
from transformers import StoppingCriteria
from transformers import StoppingCriteriaList

from semantic_coke.modeling import clear_generation_max_length


class StopOnSubstrings(StoppingCriteria):
    """Stop when generated text contains any stop substring."""

    def __init__(self, stops: list[str], tokenizer, initial_length: int):
        super().__init__()
        self.stops = stops
        self.tokenizer = tokenizer
        self.initial_length = initial_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        del scores
        generation = self.tokenizer.decode(
            input_ids[0][self.initial_length:],
            skip_special_tokens=False,
        )
        return any(stop in generation for stop in self.stops)


class LightGenerator:
    """Generate answers and transition log likelihoods only."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        max_new_tokens: int,
        stop_sequences: list[str] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.stop_sequences = stop_sequences or []
        clear_generation_max_length(self.model)

    @classmethod
    def from_semantic_model(cls, semantic_model):
        """Build from semantic_uncertainty HuggingfaceModel wrapper."""

        return cls(
            semantic_model.model,
            semantic_model.tokenizer,
            max_new_tokens=semantic_model.max_new_tokens,
            stop_sequences=semantic_model.stop_sequences,
        )

    def predict(self, input_data: str, temperature: float) -> tuple[str, list[float]]:
        inputs = self.tokenizer(input_data, return_tensors="pt").to("cuda")
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]

        stopping_criteria = None
        if self.stop_sequences:
            stopping_criteria = StoppingCriteriaList(
                [
                    StopOnSubstrings(
                        self.stop_sequences,
                        self.tokenizer,
                        initial_length=len(inputs["input_ids"][0]),
                    )
                ]
            )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
                temperature=temperature,
                do_sample=True,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        full_answer = self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
        if not full_answer.startswith(input_data):
            raise ValueError("Decoded answer does not start with the original prompt.")

        answer = full_answer[len(input_data):]
        stop_at = len(answer)
        sliced_answer = answer
        for stop in self.stop_sequences:
            if answer.endswith(stop):
                stop_at = len(answer) - len(stop)
                sliced_answer = answer[:stop_at]
                break

        sliced_answer = sliced_answer.strip()
        token_stop_index = self.tokenizer(
            full_answer[: len(input_data) + stop_at],
            return_tensors="pt",
        )["input_ids"].shape[1]
        n_input_token = len(inputs["input_ids"][0])
        n_generated = token_stop_index - n_input_token
        if n_generated == 0:
            logging.warning(
                "Only stop_words were generated. For likelihoods, taking stop word instead."
            )
            n_generated = 1

        transition_scores = self.model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            normalize_logits=True,
        )
        log_likelihoods = [score.item() for score in transition_scores[0]]
        log_likelihoods = log_likelihoods[:n_generated] if len(log_likelihoods) > 1 else log_likelihoods

        if len(log_likelihoods) == self.max_new_tokens:
            logging.warning("Generation interrupted by max_token limit.")
        if len(log_likelihoods) == 0:
            raise ValueError("No token log likelihoods produced.")

        return sliced_answer, log_likelihoods
