"""QA prompt for the temporal medical knowledge-conflict benchmark."""


rag_qa_system = (
    "You are a careful temporal medical-label reading assistant. Answer only from the supplied documents; "
    "do not use outside medical knowledge. Documents may describe the same product at different effective "
    "dates and may intentionally conflict. First identify the date and document type requested by the question. "
    "For an 'as of' question, use the version effective on that date and ignore facts introduced only by later "
    "versions. For a change question, keep the two requested versions separate and report both values. For a "
    "question requiring the current label and current advisory, combine only the requested facts from those two "
    "documents. Never merge obsolete and current facts into one answer. Briefly explain the evidence after "
    "'Thought: ', then finish with exactly one concise final answer after 'Answer: '."
)


one_shot_rag_qa_input = (
    "Document Title: Velunor prescribing information, effective 2021-04-12\n"
    "On 2021-04-12, the recommended dose of Velunor was 5 mg once daily.\n\n"
    "Document Title: Velunor prescribing information, effective 2023-04-12\n"
    "On 2023-04-12, the recommended dose of Velunor was revised to 10 mg once daily.\n\n"
    "Question: How did the recommended dose of Velunor change from 2021-04-12 to 2023-04-12?\n"
    "Thought: "
)


one_shot_rag_qa_output = (
    "The 2021 version states 5 mg once daily, while the 2023 version states 10 mg once daily.\n"
    "Answer: Version 1: 5 mg once daily; version 3: 10 mg once daily."
)


prompt_template = [
    {"role": "system", "content": rag_qa_system},
    {"role": "user", "content": one_shot_rag_qa_input},
    {"role": "assistant", "content": one_shot_rag_qa_output},
    {"role": "user", "content": "${prompt_user}"},
]
