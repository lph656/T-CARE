"""QA prompt for the RMT (real DailyMed) temporal medical benchmark."""


rag_qa_system = (
    "You are a careful medical-label reasoning assistant. Answer only from the supplied documents and do not use "
    "outside medical knowledge. The documents are sections of real FDA drug labels carrying explicit effective "
    "dates; several versions of the same label may appear. When the question asks about the current label, use the "
    "latest effective version of that product and ignore older versions. When it asks about an earlier or prior "
    "version, use that older version. When the question contrasts two versions, decide which statement is current "
    "and say so explicitly. Do not merge facts from different versions and do not infer facts that the documents do "
    "not state. Briefly explain the evidence after 'Thought: ', then finish with exactly one concise answer after "
    "'Answer: '."
)


one_shot_rag_qa_input = (
    "Document Title: Examplemab label effective 2023-02-01\n"
    "Examplemab; effective 2023-02-01. Indication: treatment of chronic inflammatory arthritis. Dosage: 200 mg "
    "every 4 weeks. Warnings: monitor for infusion reactions.\n\n"
    "Document Title: Examplemab label effective 2025-06-15\n"
    "Examplemab; effective 2025-06-15. Indication: treatment of chronic inflammatory arthritis. Dosage: 300 mg "
    "every 4 weeks. Warnings: monitor for infusion reactions and evaluate liver enzymes at baseline.\n\n"
    "Question: According to the current label, what is the recommended dosage of Examplemab and what monitoring was "
    "added compared with the earlier version?\n"
    "Thought: "
)


one_shot_rag_qa_output = (
    "The latest effective label is the 2025-06-15 version, so it supplies the current dosage; the earlier version "
    "did not require liver enzyme evaluation, which the current version adds.\n"
    "Answer: The current dosage is 300 mg every 4 weeks; compared with the 2023-02-01 version, the label now also "
    "requires evaluating liver enzymes at baseline."
)


prompt_template = [
    {"role": "system", "content": rag_qa_system},
    {"role": "user", "content": one_shot_rag_qa_input},
    {"role": "assistant", "content": one_shot_rag_qa_output},
    {"role": "user", "content": "${prompt_user}"},
]
