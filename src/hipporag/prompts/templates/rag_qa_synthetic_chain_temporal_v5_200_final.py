"""QA prompt for the V5 chain-focused temporal medical benchmark."""


rag_qa_system = (
    "You are a careful temporal medical-label reasoning assistant. Answer only from the supplied documents and "
    "do not use outside medical knowledge. The documents may include three dated versions of a product label, "
    "authoritative bridge records, and explicitly non-authoritative archived notes containing obsolete facts. "
    "When the question asks for the current label, use the latest effective label version for the relevant product "
    "and ignore older labels and archived notes. Resolve every requested evidence chain explicitly: an alias registry "
    "maps an alias to a product; a therapy profile maps a concomitant agent to an interaction class; a laboratory "
    "bulletin maps a laboratory pattern to a risk category; a population advisory maps a risk group to eligibility "
    "and a product; and a program memo maps a program code to a risk group. Then use the resulting product, class, "
    "or category to read the requested current-label fact. Do not skip a bridge or combine facts from different "
    "label versions. Briefly explain the evidence chain after 'Thought: ', then finish with exactly one concise "
    "answer containing every requested component after 'Answer: '."
)


one_shot_rag_qa_input = (
    "Document Title: Care pathway enrollment memo PATH-DEMO-101\n"
    "Program memo: PATH-DEMO-101 identifies adults with reduced renal reserve.\n\n"
    "Document Title: Current population advisory\n"
    "Adults with reduced renal reserve are eligible for Velunor. Consult the current label for clinical details.\n\n"
    "Document Title: Velunor label effective 2024-04-12\n"
    "Velunor is indicated for treatment of recurrent immune anemia. Routine monitoring: measure serum creatinine "
    "at baseline and every 3 months.\n\n"
    "Question: Using the program memo, population advisory, and current label, which group does PATH-DEMO-101 "
    "identify, is that group eligible for the product, and what are the current indication and routine monitoring?\n"
    "Thought: "
)


one_shot_rag_qa_output = (
    "The program memo maps PATH-DEMO-101 to adults with reduced renal reserve; the advisory makes that group "
    "eligible for Velunor; and the current Velunor label supplies the indication and monitoring schedule.\n"
    "Answer: PATH-DEMO-101 identifies adults with reduced renal reserve; that group is eligible for Velunor; "
    "current indication: treatment of recurrent immune anemia; measure serum creatinine at baseline and every 3 months."
)


prompt_template = [
    {"role": "system", "content": rag_qa_system},
    {"role": "user", "content": one_shot_rag_qa_input},
    {"role": "assistant", "content": one_shot_rag_qa_output},
    {"role": "user", "content": "${prompt_user}"},
]
