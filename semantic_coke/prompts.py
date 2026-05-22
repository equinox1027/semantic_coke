"""Prompt templates borrowed from the CoKE data format."""

B_INST = "[INST]"
E_INST = "[/INST]"
B_SYS = "<<SYS>>\n"
E_SYS = "\n<</SYS>>\n\n"

ANSWER_PROMPT = (
    f"{B_INST} {B_SYS}"
    "Answer the following questions. You should only output the answer, "
    "without any extra information or explanations. Do not repeat the question. "
    "If there are multiple answers, just output the most likely one. "
    "The answer should not be a sentence, just a phrase part of the answer."
    f"{E_SYS}"
    "{}\nAnswer: "
    f"{E_INST} "
)

UNKNOWN_LABEL = "Unknow"
