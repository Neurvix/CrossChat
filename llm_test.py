from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

print("Waking up the Llama 3.2 brain via Ollama...")

# Step A: Initialize the local AI model
# This hooks directly into the Ollama application running on your Mac
model = OllamaLLM(model="llama3.2:3b")

# Step B: Design the Prompt Template (The Chef's Instructions)
# We establish strict rules so the AI doesn't lie or guess wildly.
prompt_template = ChatPromptTemplate.from_template(
    """You are a helpful assistant named CrossChat. 
    Answer the question using ONLY the provided context below. 
    If you do not know the answer based on the context, say 'I cannot find that in my documents.'
    
    Context:
    {context}
    
    Question: {question}
    Answer:"""
)

# Step C: Create dummy context and a test question
sample_context = (
    "Cross Country Infotech (CCI) is located in Pune, India. It acts as a global innovation hub "
    "for its parent company, supporting healthcare staffing workflows and US accounting compliance."
)
sample_question = "Where is Cross Country Infotech located?"

print("Formulating the prompt...")
# Combine our rules, context, and question into one text block
formatted_prompt = prompt_template.format(
    context=sample_context,
    question=sample_question
)

print("Sending context to the AI brain. Awaiting response...")
# Step D: Fire it over to the model to generate the response
ai_response = model.invoke(formatted_prompt)

print("\n--- LLM RESPONSE ---")
print(ai_response)
print("--------------------\n")
print("LLM generation test completed successfully!")